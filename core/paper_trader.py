"""
Paper Trading Module - 실시간 시뮬레이션 트레이딩

백테스터(backtester.py)와 동일한 신호 로직:
  - Kalman Filter hedge ratio (증분 업데이트)
  - Confirmation entry (FLAT -> ARMED -> IN_POSITION)
  - Stop-loss cooldown
  - Adaptive lookback (halflife 기반)
  - Volatility-normalized spread
  - Hurst regime gating (옵션)
  - Rolling cointegration check (옵션)

데이터: REST API 1H 캔들 폴링 (WebSocket 불필요)
"""
from __future__ import annotations

import csv
import json
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import PaperConfig, ExchangeConfig
from utils.exchange import BinanceFuturesClient
from utils.statistics import (
    calc_spread,
    calc_zscore,
    calc_halflife,
    calc_hurst_exponent,
    calc_rolling_volatility,
    engle_granger_coint,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════
# 1. PriceHistory - deque 기반 가격 버퍼
# ══════════════════════════════════════════════
class PriceHistory:
    """고정 길이 가격 버퍼. warmup 로드 + 새 캔들 추가."""

    def __init__(self, maxlen: int = 2000) -> None:
        self.closes: deque[float] = deque(maxlen=maxlen)
        self.timestamps: deque[datetime] = deque(maxlen=maxlen)

    def load_warmup(self, df: pd.DataFrame) -> None:
        """OHLCV DataFrame에서 close 가격을 로드."""
        for ts, row in df.iterrows():
            self.timestamps.append(ts)
            self.closes.append(float(row["close"]))

    def append(self, ts: datetime, close: float) -> None:
        self.timestamps.append(ts)
        self.closes.append(close)

    @property
    def last_timestamp(self) -> Optional[datetime]:
        return self.timestamps[-1] if self.timestamps else None

    def as_series(self) -> pd.Series:
        return pd.Series(list(self.closes), dtype=np.float64)

    def __len__(self) -> int:
        return len(self.closes)


# ══════════════════════════════════════════════
# 2. KalmanState - 증분 Kalman Filter
# ══════════════════════════════════════════════
class KalmanState:
    """
    온라인 Kalman Filter (2-state: intercept, beta).
    statistics.py:calc_kalman_hedge_ratio 의 루프를 증분 방식으로 구현.
    """

    def __init__(self, delta: float = 1e-4, ve: float = 1e-3) -> None:
        self.delta = delta
        self.ve = ve
        self.theta = np.zeros(2)       # [intercept, beta]
        self.P = np.eye(2) * 1.0       # covariance
        self.R = np.eye(2) * delta     # state noise
        self.n_updates = 0

    def update(self, y: float, x: float) -> float:
        """한 바 업데이트 -> 현재 beta 반환."""
        F = np.array([1.0, x])
        P_pred = self.P + self.R

        y_hat = F @ self.theta
        e = y - y_hat
        S = F @ P_pred @ F + self.ve
        K = P_pred @ F / S

        self.theta = self.theta + K * e
        self.P = P_pred - np.outer(K, F) @ P_pred
        self.n_updates += 1

        return self.beta

    @property
    def beta(self) -> float:
        return float(self.theta[1])

    @property
    def intercept(self) -> float:
        return float(self.theta[0])

    def to_dict(self) -> dict:
        return {
            "theta": self.theta.tolist(),
            "P": self.P.tolist(),
            "n_updates": self.n_updates,
            "delta": self.delta,
            "ve": self.ve,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KalmanState":
        ks = cls(delta=d["delta"], ve=d["ve"])
        ks.theta = np.array(d["theta"])
        ks.P = np.array(d["P"])
        ks.n_updates = d["n_updates"]
        return ks


# ══════════════════════════════════════════════
# 3. SignalEngine - 상태 머신 (백테스터 복제)
# ══════════════════════════════════════════════
class SignalEngine:
    """
    FLAT -> ARMED -> IN_POSITION -> EXIT
    COOLDOWN (stop-loss 후)

    백테스터의 _simulate_rolling 상태 머신과 1:1 대응.
    """

    # 상태 상수
    FLAT = "FLAT"
    ARMED = "ARMED"
    IN_POSITION = "IN_POSITION"
    COOLDOWN = "COOLDOWN"

    @dataclass
    class Action:
        type: str           # "entry" | "exit"
        direction: str      # "short_spread" | "long_spread"
        z_val: float
        is_stop: bool = False

    def __init__(
        self,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        stop_z: float = 3.5,
        confirm_drop: float = 0.5,
        arm_timeout_bars: int = 48,
        stop_cooldown_bars: int = 24,
        use_hurst: bool = False,
        hurst_threshold: float = 0.50,
        use_coint_check: bool = False,
    ) -> None:
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.confirm_drop = confirm_drop
        self.arm_timeout_bars = arm_timeout_bars
        self.stop_cooldown_bars = stop_cooldown_bars
        self.use_hurst = use_hurst
        self.hurst_threshold = hurst_threshold
        self.use_coint_check = use_coint_check

        # 내부 상태
        self.state: str = self.FLAT
        self.direction: Optional[str] = None
        self.armed_direction: Optional[str] = None
        self.arm_start_bar: int = 0
        self.extreme_z: float = 0.0
        self.entry_z_val: float = 0.0
        self.cooldown_until_bar: int = 0
        self.bar_count: int = 0

        # 통계
        self.stats = {
            "arm_count": 0,
            "arm_confirmed": 0,
            "arm_timeouts": 0,
            "stop_count": 0,
            "cooldown_skips": 0,
            "hurst_blocks": 0,
        }

    def on_bar(
        self,
        z_val: float,
        hurst_val: float = 0.0,
        coint_valid: bool = True,
    ) -> Optional["SignalEngine.Action"]:
        """
        한 바의 Z-score를 처리하고, 진입/청산 액션을 반환.
        없으면 None.
        """
        self.bar_count += 1

        if np.isnan(z_val):
            return None

        if self.state == self.IN_POSITION:
            return self._check_exit(z_val)
        elif self.state == self.ARMED:
            return self._check_confirm(z_val)
        elif self.state == self.COOLDOWN:
            if self.bar_count >= self.cooldown_until_bar:
                self.state = self.FLAT
            else:
                self.stats["cooldown_skips"] += 1
                return None
            # fall through to FLAT check
            return self._check_entry(z_val, hurst_val, coint_valid)
        else:
            # FLAT
            return self._check_entry(z_val, hurst_val, coint_valid)

    def _check_exit(self, z_val: float) -> Optional["SignalEngine.Action"]:
        close_trade = False
        is_stop = False

        if self.direction == "short_spread":
            if z_val <= self.exit_z:
                close_trade = True
            elif z_val >= self.stop_z:
                close_trade = True
                is_stop = True
        else:  # long_spread
            if z_val >= -self.exit_z:
                close_trade = True
            elif z_val <= -self.stop_z:
                close_trade = True
                is_stop = True

        if close_trade:
            action = self.Action(
                type="exit",
                direction=self.direction,
                z_val=z_val,
                is_stop=is_stop,
            )
            if is_stop:
                self.stats["stop_count"] += 1
                self.cooldown_until_bar = self.bar_count + self.stop_cooldown_bars
                self.state = self.COOLDOWN
            else:
                self.state = self.FLAT
            self.direction = None
            return action
        return None

    def _check_confirm(self, z_val: float) -> Optional["SignalEngine.Action"]:
        if self.armed_direction == "short_spread":
            if z_val > self.extreme_z:
                self.extreme_z = z_val
            if self.extreme_z - z_val >= self.confirm_drop:
                self.stats["arm_confirmed"] += 1
                self.state = self.IN_POSITION
                self.direction = "short_spread"
                self.armed_direction = None
                self.entry_z_val = z_val
                return self.Action(type="entry", direction="short_spread", z_val=z_val)
        elif self.armed_direction == "long_spread":
            if z_val < self.extreme_z:
                self.extreme_z = z_val
            if z_val - self.extreme_z >= self.confirm_drop:
                self.stats["arm_confirmed"] += 1
                self.state = self.IN_POSITION
                self.direction = "long_spread"
                self.armed_direction = None
                self.entry_z_val = z_val
                return self.Action(type="entry", direction="long_spread", z_val=z_val)

        # 타임아웃
        if self.bar_count - self.arm_start_bar > self.arm_timeout_bars:
            self.stats["arm_timeouts"] += 1
            self.state = self.FLAT
            self.armed_direction = None
        return None

    def _check_entry(
        self, z_val: float, hurst_val: float, coint_valid: bool
    ) -> Optional["SignalEngine.Action"]:
        # Hurst gating
        if self.use_hurst and not np.isnan(hurst_val) and hurst_val >= self.hurst_threshold:
            self.stats["hurst_blocks"] += 1
            return None

        # Coint check
        if self.use_coint_check and not coint_valid:
            return None

        if z_val >= self.entry_z:
            self.state = self.ARMED
            self.armed_direction = "short_spread"
            self.arm_start_bar = self.bar_count
            self.extreme_z = z_val
            self.stats["arm_count"] += 1
        elif z_val <= -self.entry_z:
            self.state = self.ARMED
            self.armed_direction = "long_spread"
            self.arm_start_bar = self.bar_count
            self.extreme_z = z_val
            self.stats["arm_count"] += 1
        return None

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "direction": self.direction,
            "armed_direction": self.armed_direction,
            "arm_start_bar": self.arm_start_bar,
            "extreme_z": self.extreme_z,
            "entry_z_val": self.entry_z_val,
            "cooldown_until_bar": self.cooldown_until_bar,
            "bar_count": self.bar_count,
            "stats": self.stats,
        }

    def restore_state(self, d: dict) -> None:
        self.state = d["state"]
        self.direction = d["direction"]
        self.armed_direction = d["armed_direction"]
        self.arm_start_bar = d["arm_start_bar"]
        self.extreme_z = d["extreme_z"]
        self.entry_z_val = d["entry_z_val"]
        self.cooldown_until_bar = d["cooldown_until_bar"]
        self.bar_count = d["bar_count"]
        self.stats = d["stats"]


# ══════════════════════════════════════════════
# 4. TradeLogger - CSV 거래 기록
# ══════════════════════════════════════════════
class TradeLogger:
    """CSV에 거래 기록 + 시간별 equity 스냅샷."""

    _TRADE_FIELDS = [
        "timestamp", "pair", "action", "direction", "z_score",
        "hedge_ratio", "price_a", "price_b", "pnl_dollar", "equity",
        "is_stop",
    ]
    _EQUITY_FIELDS = ["timestamp", "equity", "n_positions", "n_trades"]

    def __init__(self, log_dir: str) -> None:
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        self._trade_path = os.path.join(log_dir, "trades.csv")
        self._equity_path = os.path.join(log_dir, "equity.csv")

        self._init_csv(self._trade_path, self._TRADE_FIELDS)
        self._init_csv(self._equity_path, self._EQUITY_FIELDS)

    def _init_csv(self, path: str, fields: list[str]) -> None:
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(fields)

    def log_trade(self, row: dict) -> None:
        with open(self._trade_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._TRADE_FIELDS, extrasaction="ignore")
            writer.writerow(row)

    def log_equity(self, equity: float, n_positions: int, n_trades: int) -> None:
        with open(self._equity_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._EQUITY_FIELDS, extrasaction="ignore")
            writer.writerow({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "equity": round(equity, 2),
                "n_positions": n_positions,
                "n_trades": n_trades,
            })


# ══════════════════════════════════════════════
# 5. PairPaperMonitor - 페어 1개의 전체 라이프사이클
# ══════════════════════════════════════════════
@dataclass
class PairPosition:
    direction: str
    entry_bar: int
    entry_z: float
    entry_price_a: float
    entry_price_b: float
    hedge_ratio: float
    dollar_alloc: float


class PairPaperMonitor:
    """
    페어 1개에 대한 Paper Trading 모니터.
    PriceHistory + KalmanState + SignalEngine 조합.
    """

    def __init__(
        self,
        coin_a: str,
        coin_b: str,
        dollar_alloc: float,
        cfg: PaperConfig,
        pair_overrides: dict | None = None,
    ) -> None:
        self.coin_a = coin_a
        self.coin_b = coin_b
        self.dollar_alloc = dollar_alloc
        self.cfg = cfg

        # 페어별 오버라이드 적용
        ov = pair_overrides or {}
        entry_z = ov.get("entry_z", cfg.entry_z)
        exit_z = ov.get("exit_z", cfg.exit_z)
        lookback = ov.get("lookback_window", cfg.lookback_window)
        confirm_drop = ov.get("confirm_drop", cfg.confirm_drop)

        self.lookback_window = lookback
        self.label = f"{coin_a.split('/')[0]}/{coin_b.split('/')[0]}"

        # 컴포넌트
        self.hist_a = PriceHistory()
        self.hist_b = PriceHistory()
        self.kalman = KalmanState(delta=cfg.kalman_delta, ve=cfg.kalman_ve)
        self.signal = SignalEngine(
            entry_z=entry_z,
            exit_z=exit_z,
            stop_z=cfg.stop_z,
            confirm_drop=confirm_drop,
            arm_timeout_bars=cfg.arm_timeout_bars,
            stop_cooldown_bars=cfg.stop_cooldown_bars,
            use_hurst=cfg.use_hurst,
            hurst_threshold=cfg.hurst_threshold,
            use_coint_check=cfg.use_coint_check,
        )

        # 포지션
        self.position: Optional[PairPosition] = None
        self.bar_count = 0

        # 통계
        self.total_trades = 0
        self.winning_trades = 0
        self.realized_pnl = 0.0
        self.last_z: float = 0.0
        self.last_hurst: float = 0.0

        # 비용 모델
        self._round_trip_cost = (
            2 * cfg.maker_fee + 2 * cfg.taker_fee + 4 * cfg.slippage
        )

        # Hurst 계산 카운터
        self._hurst_counter = 0

    def warmup(self, df_a: pd.DataFrame, df_b: pd.DataFrame) -> None:
        """히스토리 데이터로 Kalman 등을 워밍업."""
        idx = df_a.index.intersection(df_b.index)
        df_a = df_a.loc[idx]
        df_b = df_b.loc[idx]

        self.hist_a.load_warmup(df_a)
        self.hist_b.load_warmup(df_b)

        # Kalman 워밍업
        closes_a = df_a["close"].values
        closes_b = df_b["close"].values
        for i in range(len(closes_a)):
            self.kalman.update(float(closes_a[i]), float(closes_b[i]))

        self.bar_count = len(closes_a)

        # 초기 Z-score 계산 (대시보드 표시용)
        sa = self.hist_a.as_series()
        sb = self.hist_b.as_series()
        if len(sa) > self.lookback_window + 5:
            beta = self.kalman.beta
            vol_a = vol_b = None
            if self.cfg.vol_normalize and len(sa) > self.cfg.vol_window:
                vol_a = calc_rolling_volatility(sa, window=self.cfg.vol_window)
                vol_b = calc_rolling_volatility(sb, window=self.cfg.vol_window)
            spread = calc_spread(sa, sb, beta, vol_y=vol_a, vol_x=vol_b)
            z_series = calc_zscore(spread, self.lookback_window)
            if not z_series.empty and not np.isnan(z_series.iloc[-1]):
                self.last_z = float(z_series.iloc[-1])

        logger.info(
            "[%s] warmup done: %d bars, beta=%.4f, z=%.2f",
            self.label, self.bar_count, self.kalman.beta, self.last_z,
        )

    def on_bar(
        self, ts: datetime, close_a: float, close_b: float
    ) -> Optional[dict]:
        """
        새 1H 캔들 처리. 거래 발생 시 trade dict 반환.
        """
        self.hist_a.append(ts, close_a)
        self.hist_b.append(ts, close_b)
        self.bar_count += 1

        # Kalman 업데이트
        if self.cfg.use_kalman:
            self.kalman.update(close_a, close_b)
        beta = self.kalman.beta

        # 스프레드 + Z-score 계산
        sa = self.hist_a.as_series()
        sb = self.hist_b.as_series()

        if len(sa) < self.lookback_window + 5:
            return None

        # Adaptive lookback (주기적)
        if self.cfg.adaptive_lookback and self.bar_count % 360 == 0:
            spread_full = calc_spread(sa, sb, beta)
            hl = calc_halflife(spread_full)
            if np.isfinite(hl) and hl > 0:
                self.lookback_window = int(np.clip(
                    2 * hl, self.cfg.min_lookback, self.cfg.max_lookback
                ))
                logger.info(
                    "[%s] adaptive lookback -> %d (HL=%.1f)",
                    self.label, self.lookback_window, hl,
                )

        # Vol normalization
        vol_a = vol_b = None
        if self.cfg.vol_normalize and len(sa) > self.cfg.vol_window:
            vol_a = calc_rolling_volatility(sa, window=self.cfg.vol_window)
            vol_b = calc_rolling_volatility(sb, window=self.cfg.vol_window)

        spread = calc_spread(sa, sb, beta, vol_y=vol_a, vol_x=vol_b)
        z_series = calc_zscore(spread, self.lookback_window)
        z_val = float(z_series.iloc[-1]) if not z_series.empty else np.nan
        self.last_z = z_val if not np.isnan(z_val) else self.last_z

        # 주기적 Hurst
        hurst_val = 0.0
        if self.cfg.use_hurst:
            self._hurst_counter += 1
            if self._hurst_counter % self.cfg.hurst_step == 0 and len(spread) >= self.cfg.hurst_window:
                raw_spread = calc_spread(sa, sb, beta)
                hurst_val = calc_hurst_exponent(
                    raw_spread.iloc[-self.cfg.hurst_window:]
                )
                self.last_hurst = hurst_val
            else:
                hurst_val = self.last_hurst

        # 롤링 공적분 체크
        coint_valid = True
        if self.cfg.use_coint_check and len(sa) >= self.cfg.coint_check_window:
            _, pval = engle_granger_coint(
                sa.iloc[-self.cfg.coint_check_window:],
                sb.iloc[-self.cfg.coint_check_window:],
            )
            coint_valid = pval < self.cfg.coint_check_pvalue

        # 신호 엔진
        action = self.signal.on_bar(z_val, hurst_val, coint_valid)

        if action is None:
            return None

        if action.type == "entry":
            return self._handle_entry(action, ts, close_a, close_b, beta)
        elif action.type == "exit":
            return self._handle_exit(action, ts, close_a, close_b)
        return None

    def _handle_entry(
        self, action: SignalEngine.Action,
        ts: datetime, close_a: float, close_b: float, beta: float,
    ) -> dict:
        self.position = PairPosition(
            direction=action.direction,
            entry_bar=self.bar_count,
            entry_z=action.z_val,
            entry_price_a=close_a,
            entry_price_b=close_b,
            hedge_ratio=beta,
            dollar_alloc=self.dollar_alloc,
        )
        logger.info(
            "[%s] ENTRY %s z=%.2f beta=%.4f pa=%.4f pb=%.4f",
            self.label, action.direction, action.z_val,
            beta, close_a, close_b,
        )
        return {
            "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
            "pair": self.label,
            "action": "ENTRY",
            "direction": action.direction,
            "z_score": round(action.z_val, 4),
            "hedge_ratio": round(beta, 4),
            "price_a": close_a,
            "price_b": close_b,
            "pnl_dollar": 0.0,
            "equity": 0.0,  # 오케스트레이터에서 채움
            "is_stop": False,
        }

    def _handle_exit(
        self, action: SignalEngine.Action,
        ts: datetime, close_a: float, close_b: float,
    ) -> Optional[dict]:
        if self.position is None:
            return None

        pos = self.position
        r_a = (close_a - pos.entry_price_a) / pos.entry_price_a
        r_b = (close_b - pos.entry_price_b) / pos.entry_price_b
        beta = abs(pos.hedge_ratio)
        denom = 1.0 + beta

        if pos.direction == "short_spread":
            gross = (-r_a + beta * r_b) / denom
        else:
            gross = (r_a - beta * r_b) / denom

        # 펀딩 비용
        holding_bars = self.bar_count - pos.entry_bar
        funding_cost = 0.0
        if self.cfg.use_funding:
            funding_periods = holding_bars / 8.0
            funding_cost = 2 * self.cfg.funding_rate_8h * funding_periods

        net = gross - self._round_trip_cost - funding_cost
        pnl_dollar = net * pos.dollar_alloc

        self.total_trades += 1
        if net > 0:
            self.winning_trades += 1
        self.realized_pnl += pnl_dollar

        logger.info(
            "[%s] EXIT %s z=%.2f pnl=$%.2f (%.2f%%) stop=%s held=%dh",
            self.label, pos.direction, action.z_val,
            pnl_dollar, net * 100, action.is_stop, holding_bars,
        )

        result = {
            "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
            "pair": self.label,
            "action": "EXIT",
            "direction": pos.direction,
            "z_score": round(action.z_val, 4),
            "hedge_ratio": round(pos.hedge_ratio, 4),
            "price_a": close_a,
            "price_b": close_b,
            "pnl_dollar": round(pnl_dollar, 2),
            "equity": 0.0,  # 오케스트레이터에서 채움
            "is_stop": action.is_stop,
        }

        self.position = None
        return result

    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.winning_trades / self.total_trades

    @property
    def state_label(self) -> str:
        state = self.signal.state
        if state == SignalEngine.IN_POSITION and self.position:
            d = "S" if self.position.direction == "short_spread" else "L"
            return f"IN_POS({d})"
        if state == SignalEngine.ARMED and self.signal.armed_direction:
            d = "S" if self.signal.armed_direction == "short_spread" else "L"
            return f"ARMED({d})"
        return state

    def to_dict(self) -> dict:
        return {
            "coin_a": self.coin_a,
            "coin_b": self.coin_b,
            "dollar_alloc": self.dollar_alloc,
            "lookback_window": self.lookback_window,
            "bar_count": self.bar_count,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "realized_pnl": self.realized_pnl,
            "last_z": self.last_z,
            "kalman": self.kalman.to_dict(),
            "signal": self.signal.to_dict(),
            "position": asdict(self.position) if self.position else None,
        }

    def restore_state(self, d: dict) -> None:
        self.lookback_window = d["lookback_window"]
        self.bar_count = d["bar_count"]
        self.total_trades = d["total_trades"]
        self.winning_trades = d["winning_trades"]
        self.realized_pnl = d["realized_pnl"]
        self.last_z = d["last_z"]
        self.kalman = KalmanState.from_dict(d["kalman"])
        self.signal.restore_state(d["signal"])
        if d["position"] is not None:
            self.position = PairPosition(**d["position"])


# ══════════════════════════════════════════════
# 6. Dashboard - 콘솔 대시보드
# ══════════════════════════════════════════════
class Dashboard:
    """콘솔 대시보드 (매 폴링마다 갱신)."""

    @staticmethod
    def render(
        monitors: list[PairPaperMonitor],
        equity: float,
        initial_capital: float,
        uptime_sec: float,
    ) -> str:
        lines = []
        lines.append("")
        lines.append("=" * 78)
        hours = uptime_sec / 3600
        lines.append(
            f"  PAPER TRADING DASHBOARD   "
            f"Equity: ${equity:,.2f}  "
            f"P&L: {(equity / initial_capital - 1) * 100:+.2f}%  "
            f"Uptime: {hours:.1f}h"
        )
        lines.append("=" * 78)
        lines.append(
            f"  {'PAIR':<16} {'STATE':<12} {'Z-SCORE':>8} "
            f"{'HEDGE':>8} {'PnL($)':>10} {'#TRADES':>8} {'WIN%':>6}"
        )
        lines.append("-" * 78)

        total_pnl = 0.0
        total_trades = 0
        total_wins = 0

        for m in monitors:
            pnl = m.realized_pnl
            # 미실현 P&L (포지션 있을 때)
            unrealized = 0.0
            if m.position and len(m.hist_a) > 0 and len(m.hist_b) > 0:
                pos = m.position
                cur_a = m.hist_a.closes[-1]
                cur_b = m.hist_b.closes[-1]
                r_a = (cur_a - pos.entry_price_a) / pos.entry_price_a
                r_b = (cur_b - pos.entry_price_b) / pos.entry_price_b
                beta = abs(pos.hedge_ratio)
                denom = 1.0 + beta
                if pos.direction == "short_spread":
                    gross = (-r_a + beta * r_b) / denom
                else:
                    gross = (r_a - beta * r_b) / denom
                unrealized = gross * pos.dollar_alloc

            total_pnl += pnl + unrealized
            total_trades += m.total_trades
            total_wins += m.winning_trades

            z_str = f"{m.last_z:+.2f}" if not np.isnan(m.last_z) else "N/A"
            hedge_str = f"{m.kalman.beta:.4f}"
            pnl_str = f"${pnl + unrealized:+.2f}"
            win_str = f"{m.win_rate:.0%}" if m.total_trades > 0 else "---"

            lines.append(
                f"  {m.label:<16} {m.state_label:<12} {z_str:>8} "
                f"{hedge_str:>8} {pnl_str:>10} {m.total_trades:>8} {win_str:>6}"
            )

        lines.append("-" * 78)
        total_win_rate = (total_wins / total_trades * 100) if total_trades > 0 else 0
        lines.append(
            f"  {'PORTFOLIO':<16} {'---':<12} {'---':>8} "
            f"{'---':>8} ${total_pnl:>+9.2f} {total_trades:>8} "
            f"{total_win_rate:>5.0f}%"
        )
        lines.append("=" * 78)
        lines.append(
            f"  Last update: "
            f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC"
            f"   Press Ctrl+C to stop"
        )
        lines.append("")
        return "\n".join(lines)


# ══════════════════════════════════════════════
# 7. PaperTrader - 최상위 오케스트레이터
# ══════════════════════════════════════════════
class PaperTrader:
    """
    Paper Trading 오케스트레이터.
    1. 자본 배분 + PairPaperMonitor 생성
    2. warmup: 히스토리 데이터 로드
    3. 폴링 루프: 분마다 새 1H 캔들 체크
    4. Ctrl+C -> state 저장
    """

    def __init__(
        self,
        exchange_cfg: ExchangeConfig,
        paper_cfg: PaperConfig,
        pairs_config: list[dict],
    ) -> None:
        self.exchange_cfg = exchange_cfg
        self.cfg = paper_cfg
        self.pairs_config = pairs_config
        self.client = BinanceFuturesClient(exchange_cfg)
        self.trade_logger = TradeLogger(paper_cfg.trade_log_dir)

        self.monitors: list[PairPaperMonitor] = []
        self.equity = paper_cfg.initial_capital
        self.initial_capital = paper_cfg.initial_capital
        self.start_time = 0.0

        # 마지막으로 처리한 캔들 timestamp (심볼별)
        self._last_candle_ts: dict[str, datetime] = {}

    def _build_monitors(self) -> None:
        """페어별 모니터 생성 + 자본 배분."""
        total_alloc = sum(p.get("allocation_pct", 1.0 / len(self.pairs_config))
                          for p in self.pairs_config)

        for pair_cfg in self.pairs_config:
            alloc_pct = pair_cfg.get("allocation_pct", 1.0 / len(self.pairs_config))
            # 비율 정규화 (총합 != 1.0 방지)
            normalized = alloc_pct / total_alloc
            dollar_alloc = self.initial_capital * self.cfg.position_size_pct * normalized

            monitor = PairPaperMonitor(
                coin_a=pair_cfg["coin_a"],
                coin_b=pair_cfg["coin_b"],
                dollar_alloc=dollar_alloc,
                cfg=self.cfg,
                pair_overrides=pair_cfg,
            )
            self.monitors.append(monitor)

    def _warmup_all(self) -> None:
        """모든 페어의 히스토리 데이터를 로드."""
        warmup_bars = self.cfg.warmup_bars
        # warmup_bars + 여유분
        since_ms = int((time.time() - (warmup_bars + 50) * 3600) * 1000)

        # 모든 심볼 수집 (중복 제거)
        symbols = set()
        for m in self.monitors:
            symbols.add(m.coin_a)
            symbols.add(m.coin_b)

        # 데이터 캐시
        ohlcv_cache: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            logger.info("Fetching warmup data for %s ...", sym)
            df = self.client.fetch_ohlcv(sym, "1h", since_ms=since_ms)
            ohlcv_cache[sym] = df
            logger.info("  -> %d bars (latest: %s)", len(df), df.index[-1] if len(df) > 0 else "N/A")

        # 각 모니터에 warmup
        for m in self.monitors:
            df_a = ohlcv_cache[m.coin_a]
            df_b = ohlcv_cache[m.coin_b]
            m.warmup(df_a, df_b)

            # 마지막 캔들 TS 기록
            if len(df_a) > 0:
                self._last_candle_ts[m.coin_a] = df_a.index[-1]
            if len(df_b) > 0:
                self._last_candle_ts[m.coin_b] = df_b.index[-1]

    def _fetch_latest_candles(self) -> dict[str, tuple[datetime, float]]:
        """
        모든 심볼의 최신 완성 캔들을 가져온다.
        새 캔들이 있으면 {symbol: (timestamp, close)} 반환.
        """
        symbols = set()
        for m in self.monitors:
            symbols.add(m.coin_a)
            symbols.add(m.coin_b)

        result: dict[str, tuple[datetime, float]] = {}
        for sym in symbols:
            try:
                candles = self.client._exchange.fetch_ohlcv(
                    sym, timeframe="1h", limit=2,
                )
                if not candles or len(candles) < 2:
                    continue
                # 마지막 완성 캔들 (인덱스 -2, 현재 형성 중인 캔들은 -1)
                completed = candles[-2]
                # tz-naive로 통일 (fetch_ohlcv가 tz-naive 반환)
                ts = pd.Timestamp(completed[0], unit="ms")
                close = float(completed[4])

                last_ts = self._last_candle_ts.get(sym)
                if last_ts is None or ts > last_ts:
                    result[sym] = (ts, close)
            except Exception as e:
                logger.warning("Failed to fetch %s: %s", sym, e)

        return result

    def _process_new_candles(self, new_candles: dict[str, tuple[datetime, float]]) -> None:
        """새 캔들을 모든 모니터에 전달."""
        for m in self.monitors:
            ts_a = new_candles.get(m.coin_a)
            ts_b = new_candles.get(m.coin_b)

            if ts_a is None or ts_b is None:
                continue

            ts, close_a = ts_a
            _, close_b = ts_b

            trade = m.on_bar(ts, close_a, close_b)

            if trade is not None:
                trade["equity"] = round(self.equity + self._total_unrealized_pnl(), 2)
                self.trade_logger.log_trade(trade)

                # exit 시 equity 업데이트
                if trade["action"] == "EXIT":
                    self.equity += trade["pnl_dollar"]

        # 마지막 캔들 TS 업데이트
        for sym, (ts, _) in new_candles.items():
            self._last_candle_ts[sym] = ts

    def _total_unrealized_pnl(self) -> float:
        """모든 오픈 포지션의 미실현 P&L 합계."""
        total = 0.0
        for m in self.monitors:
            if m.position and len(m.hist_a) > 0 and len(m.hist_b) > 0:
                pos = m.position
                cur_a = m.hist_a.closes[-1]
                cur_b = m.hist_b.closes[-1]
                r_a = (cur_a - pos.entry_price_a) / pos.entry_price_a
                r_b = (cur_b - pos.entry_price_b) / pos.entry_price_b
                beta = abs(pos.hedge_ratio)
                denom = 1.0 + beta
                if pos.direction == "short_spread":
                    gross = (-r_a + beta * r_b) / denom
                else:
                    gross = (r_a - beta * r_b) / denom
                total += gross * pos.dollar_alloc
        return total

    def save_state(self) -> None:
        """현재 상태를 JSON으로 저장."""
        state = {
            "equity": self.equity,
            "initial_capital": self.initial_capital,
            "start_time": self.start_time,
            "last_candle_ts": {
                sym: ts.isoformat() for sym, ts in self._last_candle_ts.items()
            },
            "monitors": [m.to_dict() for m in self.monitors],
        }
        state_path = self.cfg.state_file
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)
        logger.info("State saved to %s", state_path)

    def load_state(self) -> bool:
        """저장된 상태를 복원. 성공 시 True."""
        state_path = self.cfg.state_file
        if not os.path.exists(state_path):
            logger.warning("No state file found at %s", state_path)
            return False

        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)

        self.equity = state["equity"]
        self.initial_capital = state["initial_capital"]
        self.start_time = state["start_time"]

        for sym, ts_str in state["last_candle_ts"].items():
            self._last_candle_ts[sym] = pd.Timestamp(ts_str)

        # 모니터 상태 복원
        for i, mon_state in enumerate(state["monitors"]):
            if i < len(self.monitors):
                self.monitors[i].restore_state(mon_state)

        logger.info("State restored from %s (equity=$%.2f)", state_path, self.equity)
        return True

    def run(self, resume: bool = False) -> None:
        """
        메인 루프.
        1. 모니터 생성
        2. warmup (또는 resume)
        3. 폴링 루프
        """
        print("\n--- Paper Trading System ---")
        print(f"  Capital : ${self.cfg.initial_capital:,.2f}")
        print(f"  Pairs   : {len(self.pairs_config)}")
        print(f"  Kalman  : {'ON' if self.cfg.use_kalman else 'OFF'}")
        print(f"  Hurst   : {'ON' if self.cfg.use_hurst else 'OFF'}")
        print(f"  Funding : {'ON' if self.cfg.use_funding else 'OFF'} ({self.cfg.funding_rate_8h:.4%}/8h)")
        print(f"  Poll    : every {self.cfg.poll_interval_sec:.0f}s")
        print()

        # 1. 모니터 생성
        self._build_monitors()

        # 2. warmup
        if resume:
            self._warmup_all()
            restored = self.load_state()
            if not restored:
                print("[WARN] No saved state found, starting fresh.")
        else:
            self._warmup_all()

        self.start_time = self.start_time or time.time()

        # equity 기반 로깅
        n_open = sum(1 for m in self.monitors if m.position is not None)
        n_trades = sum(m.total_trades for m in self.monitors)
        self.trade_logger.log_equity(self.equity, n_open, n_trades)

        print("Warmup complete. Starting poll loop...")
        dashboard = Dashboard()

        # 3. 폴링 루프
        try:
            while True:
                new_candles = self._fetch_latest_candles()
                if new_candles:
                    n_new = len(new_candles)
                    logger.info("New candles: %d symbols", n_new)
                    self._process_new_candles(new_candles)

                    # equity 로깅
                    n_open = sum(1 for m in self.monitors if m.position is not None)
                    n_trades = sum(m.total_trades for m in self.monitors)
                    self.trade_logger.log_equity(
                        self.equity + self._total_unrealized_pnl(),
                        n_open, n_trades,
                    )

                # 대시보드 출력
                uptime = time.time() - self.start_time
                total_equity = self.equity + self._total_unrealized_pnl()
                dash_str = dashboard.render(
                    self.monitors, total_equity,
                    self.initial_capital, uptime,
                )
                # 화면 클리어 + 출력
                print("\033[2J\033[H" + dash_str, flush=True)

                time.sleep(self.cfg.poll_interval_sec)

        except KeyboardInterrupt:
            print("\n\nShutting down...")
            self.save_state()
            # 최종 대시보드
            uptime = time.time() - self.start_time
            total_equity = self.equity + self._total_unrealized_pnl()
            print(Dashboard.render(
                self.monitors, total_equity,
                self.initial_capital, uptime,
            ))
            print(f"State saved. Resume with: python main.py paper --resume")
