"""
모듈 2 – Backtesting Engine (Rolling Walk-Forward) v2

v2 핵심 개선:
  1. Kalman Filter hedge ratio (바 단위 연속 적응)
  2. Hurst exponent 레짐 게이팅 (H >= 0.5면 진입 차단)
  3. Adaptive lookback (half-life 연동, 2×HL)
  4. Volatility-normalized spread

하위 호환:
  - use_kalman=False → 기존 OLS 방식
  - adaptive_lookback=False → 고정 lookback
  - vol_normalize=False → 기존 raw spread

수수료 모델:
  - 1 라운드트립 = 2·(maker_fee + taker_fee + 2·slippage)
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import BacktestConfig
from utils.statistics import (
    calc_hedge_ratio,
    calc_kalman_hedge_ratio,
    calc_spread,
    calc_zscore,
    calc_halflife,
    calc_rolling_hurst,
    calc_rolling_volatility,
    calc_rolling_roc,
    engle_granger_coint,
)

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    entry_idx: int
    exit_idx: int
    direction: str          # 'long_spread' | 'short_spread'
    entry_z: float
    exit_z: float
    gross_return: float     # 수수료 전
    net_return: float       # 수수료 후
    entry_time: str = ""
    exit_time: str = ""
    is_stop: bool = False   # 손절 여부


@dataclass
class BacktestReport:
    total_trades: int
    win_rate: float
    cumulative_return: float
    cagr: float
    max_drawdown: float
    ev_per_trade: float
    sharpe_ratio: float = 0.0
    trades: list[Trade] = field(default_factory=list)
    # Walk-forward 관련
    train_size: int = 0
    test_size: int = 0
    optimized_params: dict = field(default_factory=dict)
    # Rolling 통계
    rolling_stats: dict = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"{'='*55}",
            f"  Total Trades     : {self.total_trades}",
            f"  Win Rate         : {self.win_rate:.2%}",
            f"  Cumulative Return: {self.cumulative_return:.2%}",
            f"  CAGR             : {self.cagr:.2%}",
            f"  Max Drawdown     : {self.max_drawdown:.2%}",
            f"  Sharpe Ratio     : {self.sharpe_ratio:.4f}",
            f"  EV / Trade       : {self.ev_per_trade:.4%}",
        ]
        if self.train_size > 0:
            lines.append(f"  Train Bars       : {self.train_size}")
            lines.append(f"  Test Bars        : {self.test_size}")
        if self.optimized_params:
            lines.append(f"  Optimized Params : {self.optimized_params}")
        if self.rolling_stats:
            rs = self.rolling_stats
            lines.append(f"  Hedge Refits     : {rs.get('refit_count', 0)}")
            lines.append(f"  Coint Failures   : {rs.get('coint_failures', 0)}")
            lines.append(f"  Cooldown Skips   : {rs.get('cooldown_skips', 0)}")
            lines.append(f"  Stop-Loss Trades : {rs.get('stop_trades', 0)}")
            lines.append(f"  Armed            : {rs.get('arm_count', 0)}")
            lines.append(f"  Confirmed        : {rs.get('arm_confirmed', 0)}")
            lines.append(f"  Arm Timeouts     : {rs.get('arm_timeouts', 0)}")
            lines.append(f"  Hurst Blocks     : {rs.get('hurst_blocks', 0)}")
            lines.append(f"  Momentum Blocks  : {rs.get('momentum_blocks', 0)}")
            lines.append(f"  Final Lookback   : {rs.get('final_lookback', 'N/A')}")
        lines.append(f"{'='*55}")
        return "\n".join(lines)


class Backtester:
    """
    페어 트레이딩 백테스트 엔진 v2

    walk_forward=True: Rolling Walk-Forward
      - 첫 min_train_bars를 학습 구간으로 사용
      - Kalman Filter hedge ratio (causal, bar-by-bar)
      - Hurst regime gating (H >= threshold → 진입 차단)
      - Adaptive lookback (2 × half-life)
      - Vol-normalized spread

    walk_forward=False: Static (Grid Search 최적화용)
    """

    def __init__(
        self,
        price_a: pd.Series,
        price_b: pd.Series,
        cfg: BacktestConfig,
        walk_forward: bool = True,
    ) -> None:
        assert len(price_a) == len(price_b), "시계열 길이 불일치"
        self._pa_full = price_a.reset_index(drop=True)
        self._pb_full = price_b.reset_index(drop=True)
        self._timestamps = price_a.index
        self._cfg = cfg
        self._walk_forward = walk_forward

        n = len(self._pa_full)
        if walk_forward:
            self._train_end = min(cfg.min_train_bars, n)
        else:
            self._train_end = n

        # ── Kalman hedge ratio (전체 시계열, causal) ──
        if cfg.use_kalman:
            self._kalman_betas, self._kalman_intercepts = calc_kalman_hedge_ratio(
                self._pa_full, self._pb_full,
                delta=cfg.kalman_delta, ve=cfg.kalman_ve,
            )
        else:
            self._kalman_betas = None
            self._kalman_intercepts = None

        # ── Rolling volatility (사전 계산) ──
        if cfg.vol_normalize:
            self._vol_a = calc_rolling_volatility(self._pa_full, window=cfg.vol_window)
            self._vol_b = calc_rolling_volatility(self._pb_full, window=cfg.vol_window)
        else:
            self._vol_a = None
            self._vol_b = None

        # ── 초기 헤지 비율 + 스프레드 ──
        pa_train = self._pa_full.iloc[:self._train_end]
        pb_train = self._pb_full.iloc[:self._train_end]

        if cfg.use_kalman:
            # Kalman betas up to train_end
            hedge = self._kalman_betas[:self._train_end][-1]
            self._hedge = float(hedge)
            self._spread = calc_spread(
                self._pa_full, self._pb_full,
                self._kalman_betas,
                vol_y=self._vol_a if cfg.vol_normalize else None,
                vol_x=self._vol_b if cfg.vol_normalize else None,
            )
        else:
            self._hedge = calc_hedge_ratio(pa_train, pb_train)
            self._spread = calc_spread(
                self._pa_full, self._pb_full, self._hedge,
                vol_y=self._vol_a if cfg.vol_normalize else None,
                vol_x=self._vol_b if cfg.vol_normalize else None,
            )

        self._zscore = calc_zscore(self._spread, cfg.lookback_window)

        # ── Rolling Hurst (사전 계산) ──
        self._hurst_series = calc_rolling_hurst(
            self._spread,
            window=cfg.hurst_window,
            step=cfg.hurst_step,
        )

        # ── Momentum filter (사전 계산) ──
        if cfg.use_momentum_filter:
            self._mom_a = calc_rolling_roc(self._pa_full, cfg.momentum_window)
            self._mom_b = calc_rolling_roc(self._pb_full, cfg.momentum_window)
        else:
            self._mom_a = None
            self._mom_b = None

        # 라운드트립 비용
        self._round_trip_cost = (
            2 * cfg.maker_fee + 2 * cfg.taker_fee + 4 * cfg.slippage
        )

    # ───────────────────────────────────────────
    # public API
    # ───────────────────────────────────────────
    def run(self) -> BacktestReport:
        """기본 실행: walk-forward면 rolling, 아니면 static"""
        if self._walk_forward:
            trades, stats = self._simulate_rolling(
                start_idx=self._train_end,
            )
        else:
            trades = self._simulate_static(
                start_idx=self._cfg.lookback_window,
            )
            stats = {}

        report = self._build_report(trades)
        report.train_size = self._train_end
        report.test_size = len(self._pa_full) - self._train_end
        report.rolling_stats = stats
        return report

    def optimize_params(self) -> dict:
        """
        Train 구간에서 Grid Search → 최적 파라미터

        v2: Kalman betas + Hurst는 이미 사전 계산됨
        adaptive_lookback 시 lookback grid = [adaptive_value] 1개 또는 소규모
        """
        entry_z_grid = [1.5, 2.0, 2.5]
        exit_z_grid = [0.0, 0.3, 0.5, 0.8]
        confirm_drop_grid = [0.3, 0.5, 0.8]

        # Adaptive lookback: train 구간의 half-life 기반
        if self._cfg.adaptive_lookback:
            train_spread = self._spread.iloc[:self._train_end]
            hl_calc_start = max(0, self._train_end - self._cfg.halflife_calc_window)
            recent_spread = self._spread.iloc[hl_calc_start:self._train_end]
            hl = calc_halflife(recent_spread)
            if np.isfinite(hl) and hl > 0:
                adaptive_lw = int(np.clip(2 * hl, self._cfg.min_lookback, self._cfg.max_lookback))
            else:
                adaptive_lw = self._cfg.lookback_window
            # 소규모 그리드: adaptive +/- 약간
            lookback_grid = sorted(set([
                max(self._cfg.min_lookback, adaptive_lw),
            ]))
        else:
            lookback_grid = [30, 60, 120]

        best_sharpe = -np.inf
        best_params = {
            "entry_z": self._cfg.entry_z,
            "exit_z": self._cfg.exit_z,
            "lookback_window": self._cfg.lookback_window,
            "confirm_drop": self._cfg.confirm_drop,
            "sharpe": 0.0,
        }

        # lookback별 zscore 캐싱
        zscore_cache = {}
        for lw in lookback_grid:
            zscore_cache[lw] = calc_zscore(self._spread, lw)

        for ez, xz, lw, cd in itertools.product(
            entry_z_grid, exit_z_grid, lookback_grid, confirm_drop_grid
        ):
            if xz >= ez:
                continue
            try:
                trades = self._simulate_static(
                    start_idx=lw,
                    end_idx=self._train_end,
                    zscore_override=zscore_cache[lw],
                    entry_z_override=ez,
                    exit_z_override=xz,
                    confirm_drop_override=cd,
                    hurst_override=self._hurst_series,
                )
                if len(trades) < 5:
                    continue
                report = self._build_report(trades)
                if report.sharpe_ratio > best_sharpe:
                    best_sharpe = report.sharpe_ratio
                    best_params = {
                        "entry_z": ez,
                        "exit_z": xz,
                        "lookback_window": lw,
                        "confirm_drop": cd,
                        "sharpe": round(float(report.sharpe_ratio), 4),
                    }
            except Exception:
                continue

        logger.info("Best params (train): %s", best_params)
        return best_params

    def run_with_optimized_params(self) -> BacktestReport:
        """
        1) Train에서 Grid Search → 최적 파라미터
        2) 최적 파라미터로 Rolling Walk-Forward 시뮬레이션
        """
        params = self.optimize_params()

        if self._walk_forward:
            trades, stats = self._simulate_rolling(
                start_idx=self._train_end,
                entry_z=params["entry_z"],
                exit_z=params["exit_z"],
                lookback_window=params["lookback_window"],
                confirm_drop=params["confirm_drop"],
            )
        else:
            trades = self._simulate_static(
                start_idx=params["lookback_window"],
                entry_z_override=params["entry_z"],
                exit_z_override=params["exit_z"],
                zscore_override=calc_zscore(self._spread, params["lookback_window"]),
                confirm_drop_override=params["confirm_drop"],
                hurst_override=self._hurst_series,
            )
            stats = {}

        report = self._build_report(trades)
        report.train_size = self._train_end
        report.test_size = len(self._pa_full) - self._train_end
        report.optimized_params = params
        report.rolling_stats = stats
        return report

    # ───────────────────────────────────────────
    # Rolling Walk-Forward 시뮬레이션 (v2)
    # ───────────────────────────────────────────
    def _simulate_rolling(
        self,
        start_idx: int | None = None,
        entry_z: float | None = None,
        exit_z: float | None = None,
        lookback_window: int | None = None,
        confirm_drop: float | None = None,
    ) -> tuple[list[Trade], dict]:
        """
        Rolling Walk-Forward with v2 adaptive mechanisms:
          - Kalman hedge ratio (causal, 사전 계산) → 매 refit시 spread/zscore 갱신
          - Hurst regime gating: H < threshold만 진입 허용
          - Adaptive lookback: 2 × rolling half-life (refit 시 갱신)
          - Vol-normalized spread (사전 계산)
          - 기존: Confirmation entry, cooldown, 공적분 체크 (보조)
        """
        ez = entry_z if entry_z is not None else self._cfg.entry_z
        xz = exit_z if exit_z is not None else self._cfg.exit_z
        lw = lookback_window if lookback_window is not None else self._cfg.lookback_window
        cd = confirm_drop if confirm_drop is not None else self._cfg.confirm_drop
        arm_timeout = self._cfg.arm_timeout_bars
        start = start_idx if start_idx is not None else self._cfg.min_train_bars

        n = len(self._pa_full)
        refit_interval = self._cfg.refit_interval_bars
        cooldown_duration = self._cfg.stop_cooldown_bars
        coint_window = self._cfg.coint_check_window
        coint_pval_threshold = self._cfg.coint_check_pvalue
        hurst_threshold = self._cfg.hurst_threshold

        # ── 초기 spread/zscore ──
        if self._cfg.use_kalman:
            # Kalman betas are pre-computed for entire series (causal)
            hedge_arr = self._kalman_betas
            spread = calc_spread(
                self._pa_full, self._pb_full, hedge_arr,
                vol_y=self._vol_a if self._cfg.vol_normalize else None,
                vol_x=self._vol_b if self._cfg.vol_normalize else None,
            )
        else:
            hedge_scalar = calc_hedge_ratio(
                self._pa_full.iloc[:start], self._pb_full.iloc[:start]
            )
            spread = calc_spread(
                self._pa_full, self._pb_full, hedge_scalar,
                vol_y=self._vol_a if self._cfg.vol_normalize else None,
                vol_x=self._vol_b if self._cfg.vol_normalize else None,
            )

        # Adaptive lookback: refit 시 갱신
        if self._cfg.adaptive_lookback:
            hl_calc_start = max(0, start - self._cfg.halflife_calc_window)
            recent_hl = calc_halflife(spread.iloc[hl_calc_start:start])
            if np.isfinite(recent_hl) and recent_hl > 0:
                lw = int(np.clip(2 * recent_hl, self._cfg.min_lookback, self._cfg.max_lookback))

        zscore = calc_zscore(spread, lw)

        # Hurst series (사전 계산)
        hurst_series = self._hurst_series

        # 초기 공적분 검증 (보조 안전장치)
        if self._cfg.use_coint_check:
            cw_start = max(0, start - coint_window)
            _, pval = engle_granger_coint(
                self._pa_full.iloc[cw_start:start],
                self._pb_full.iloc[cw_start:start],
            )
            coint_valid = pval < coint_pval_threshold
        else:
            coint_valid = True

        next_refit = start + refit_interval

        # ── 상태 (FLAT / ARMED / IN_POSITION) ──
        trades: list[Trade] = []
        in_position = False
        armed = False
        armed_direction: Optional[str] = None
        arm_start = 0
        extreme_z = 0.0
        direction: Optional[str] = None
        entry_idx = 0
        entry_z_val = 0.0
        cooldown_until = 0

        # ── 통계 ──
        refit_count = 0
        coint_failures = 0
        cooldown_skips = 0
        stop_count = 0
        arm_count = 0
        arm_timeouts = 0
        arm_confirmed = 0
        hurst_blocks = 0
        momentum_blocks = 0

        # ── Momentum arrays (사전 계산) ──
        mom_a = self._mom_a
        mom_b = self._mom_b
        mom_threshold = self._cfg.momentum_threshold

        for i in range(start, n):
            # ── Periodic Refit ──
            if i >= next_refit:
                refit_count += 1

                if not self._cfg.use_kalman:
                    # OLS: refit hedge ratio (expanding window)
                    hedge_scalar = calc_hedge_ratio(
                        self._pa_full.iloc[:i], self._pb_full.iloc[:i]
                    )
                    spread = calc_spread(
                        self._pa_full, self._pb_full, hedge_scalar,
                        vol_y=self._vol_a if self._cfg.vol_normalize else None,
                        vol_x=self._vol_b if self._cfg.vol_normalize else None,
                    )
                # Kalman: spread already uses causal betas, but recompute
                # zscore with possibly updated lookback
                if self._cfg.use_kalman:
                    spread = calc_spread(
                        self._pa_full, self._pb_full, self._kalman_betas,
                        vol_y=self._vol_a if self._cfg.vol_normalize else None,
                        vol_x=self._vol_b if self._cfg.vol_normalize else None,
                    )

                # Adaptive lookback 재계산
                if self._cfg.adaptive_lookback:
                    hl_calc_start = max(0, i - self._cfg.halflife_calc_window)
                    recent_hl = calc_halflife(spread.iloc[hl_calc_start:i])
                    if np.isfinite(recent_hl) and recent_hl > 0:
                        lw = int(np.clip(
                            2 * recent_hl,
                            self._cfg.min_lookback,
                            self._cfg.max_lookback,
                        ))

                zscore = calc_zscore(spread, lw)
                next_refit = i + refit_interval

                # 최종 상태를 프로퍼티용으로 저장
                if self._cfg.use_kalman:
                    self._hedge = float(self._kalman_betas[i])
                else:
                    self._hedge = hedge_scalar
                self._spread = spread
                self._zscore = zscore

                # 경량 공적분 체크 (보조 안전장치)
                if self._cfg.use_coint_check:
                    cw_start = max(0, i - coint_window)
                    _, pval = engle_granger_coint(
                        self._pa_full.iloc[cw_start:i],
                        self._pb_full.iloc[cw_start:i],
                    )
                    coint_valid = pval < coint_pval_threshold
                    if not coint_valid:
                        coint_failures += 1
                        logger.debug("Coint failed at bar %d (p=%.4f)", i, pval)

            z_val = zscore.iloc[i]
            if np.isnan(z_val):
                continue

            if in_position:
                # ── 청산 조건 ──
                close_trade = False
                is_stop = False

                if direction == "short_spread":
                    if z_val <= xz:
                        close_trade = True
                    elif z_val >= self._cfg.stop_z:
                        close_trade = True
                        is_stop = True
                else:  # long_spread
                    if z_val >= -xz:
                        close_trade = True
                    elif z_val <= -self._cfg.stop_z:
                        close_trade = True
                        is_stop = True

                if close_trade:
                    gross = self._calc_gross_return(entry_idx, i, direction)
                    funding = self._calc_funding_cost(entry_idx, i)
                    net = gross - self._round_trip_cost - funding
                    trades.append(
                        Trade(
                            entry_idx=entry_idx,
                            exit_idx=i,
                            direction=direction,
                            entry_z=round(entry_z_val, 4),
                            exit_z=round(z_val, 4),
                            gross_return=round(gross, 6),
                            net_return=round(net, 6),
                            entry_time=(
                                str(self._timestamps[entry_idx])
                                if entry_idx < len(self._timestamps) else ""
                            ),
                            exit_time=(
                                str(self._timestamps[i])
                                if i < len(self._timestamps) else ""
                            ),
                            is_stop=is_stop,
                        )
                    )
                    in_position = False
                    direction = None

                    if is_stop:
                        stop_count += 1
                        cooldown_until = i + cooldown_duration

            elif armed:
                # ── ARMED 상태: 피크 갱신 / 확인 / 타임아웃 ──
                if armed_direction == "short_spread":
                    # 피크 갱신 (z가 더 높아지면)
                    if z_val > extreme_z:
                        extreme_z = z_val
                    # 확인: 피크에서 confirm_drop 이상 되돌아옴
                    if extreme_z - z_val >= cd:
                        # Momentum filter: short A, long B -> A가 최근 outperform 해야
                        if mom_a is not None:
                            rel_mom = mom_a[i] - mom_b[i]
                            if np.isnan(rel_mom) or rel_mom <= mom_threshold:
                                momentum_blocks += 1
                                armed = False
                                armed_direction = None
                                continue
                        arm_confirmed += 1
                        in_position = True
                        armed = False
                        direction = "short_spread"
                        entry_idx = i
                        entry_z_val = z_val
                elif armed_direction == "long_spread":
                    # 트러프 갱신 (z가 더 낮아지면)
                    if z_val < extreme_z:
                        extreme_z = z_val
                    # 확인: 트러프에서 confirm_drop 이상 되돌아옴
                    if z_val - extreme_z >= cd:
                        # Momentum filter: long A, short B -> B가 최근 outperform 해야
                        if mom_a is not None:
                            rel_mom = mom_b[i] - mom_a[i]
                            if np.isnan(rel_mom) or rel_mom <= mom_threshold:
                                momentum_blocks += 1
                                armed = False
                                armed_direction = None
                                continue
                        arm_confirmed += 1
                        in_position = True
                        armed = False
                        direction = "long_spread"
                        entry_idx = i
                        entry_z_val = z_val

                # 타임아웃 체크
                if armed and (i - arm_start > arm_timeout):
                    arm_timeouts += 1
                    armed = False
                    armed_direction = None

            else:
                # ── FLAT 상태 ──
                # Cooldown 체크
                if i < cooldown_until:
                    cooldown_skips += 1
                    continue

                # Hurst regime 게이팅 (v2: 공적분 체크 대체)
                if self._cfg.use_hurst:
                    h_val = hurst_series.iloc[i]
                    if not np.isnan(h_val) and h_val >= hurst_threshold:
                        hurst_blocks += 1
                        continue

                # 공적분 체크 (보조 안전장치)
                if not coint_valid:
                    continue

                # z 돌파 → ARMED
                if z_val >= ez:
                    armed = True
                    armed_direction = "short_spread"
                    arm_start = i
                    extreme_z = z_val
                    arm_count += 1
                elif z_val <= -ez:
                    armed = True
                    armed_direction = "long_spread"
                    arm_start = i
                    extreme_z = z_val
                    arm_count += 1

        stats = {
            "refit_count": refit_count,
            "coint_failures": coint_failures,
            "cooldown_skips": cooldown_skips,
            "stop_trades": stop_count,
            "arm_count": arm_count,
            "arm_timeouts": arm_timeouts,
            "arm_confirmed": arm_confirmed,
            "hurst_blocks": hurst_blocks,
            "momentum_blocks": momentum_blocks,
            "final_lookback": lw,
        }
        return trades, stats

    # ───────────────────────────────────────────
    # Static 시뮬레이션 (Grid Search용) — v2
    # ───────────────────────────────────────────
    def _simulate_static(
        self,
        start_idx: int | None = None,
        end_idx: int | None = None,
        zscore_override: pd.Series | None = None,
        entry_z_override: float | None = None,
        exit_z_override: float | None = None,
        confirm_drop_override: float | None = None,
        hurst_override: pd.Series | None = None,
    ) -> list[Trade]:
        """Refit/cooldown/coint check 없는 시뮬레이션 (최적화용)
        + confirmation entry + Hurst 게이팅 (v2)"""
        z_series = zscore_override if zscore_override is not None else self._zscore
        z = z_series.values
        n = end_idx if end_idx is not None else len(z)
        start = start_idx if start_idx is not None else self._cfg.lookback_window
        ez = entry_z_override if entry_z_override is not None else self._cfg.entry_z
        xz = exit_z_override if exit_z_override is not None else self._cfg.exit_z
        cd = confirm_drop_override if confirm_drop_override is not None else self._cfg.confirm_drop
        arm_timeout = self._cfg.arm_timeout_bars
        hurst_threshold = self._cfg.hurst_threshold

        # Hurst gating
        h_series = hurst_override if hurst_override is not None else self._hurst_series
        h_vals = h_series.values if h_series is not None else None

        # Momentum filter
        mom_a = self._mom_a
        mom_b = self._mom_b
        mom_threshold = self._cfg.momentum_threshold

        trades: list[Trade] = []
        in_position = False
        armed = False
        armed_direction: Optional[str] = None
        arm_start = 0
        extreme_z = 0.0
        direction: Optional[str] = None
        entry_idx = 0
        entry_z_val = 0.0

        for i in range(start, n):
            if np.isnan(z[i]):
                continue

            if in_position:
                close_trade = False
                if direction == "short_spread":
                    if z[i] <= xz:
                        close_trade = True
                    elif z[i] >= self._cfg.stop_z:
                        close_trade = True
                else:
                    if z[i] >= -xz:
                        close_trade = True
                    elif z[i] <= -self._cfg.stop_z:
                        close_trade = True

                if close_trade:
                    gross = self._calc_gross_return(entry_idx, i, direction)
                    funding = self._calc_funding_cost(entry_idx, i)
                    net = gross - self._round_trip_cost - funding
                    trades.append(
                        Trade(
                            entry_idx=entry_idx,
                            exit_idx=i,
                            direction=direction,
                            entry_z=round(entry_z_val, 4),
                            exit_z=round(z[i], 4),
                            gross_return=round(gross, 6),
                            net_return=round(net, 6),
                            entry_time=(
                                str(self._timestamps[entry_idx])
                                if entry_idx < len(self._timestamps) else ""
                            ),
                            exit_time=(
                                str(self._timestamps[i])
                                if i < len(self._timestamps) else ""
                            ),
                        )
                    )
                    in_position = False
                    direction = None

            elif armed:
                # ── ARMED: 피크 갱신 / 확인 / 타임아웃 ──
                if armed_direction == "short_spread":
                    if z[i] > extreme_z:
                        extreme_z = z[i]
                    if extreme_z - z[i] >= cd:
                        # Momentum filter
                        if mom_a is not None:
                            rel_mom = mom_a[i] - mom_b[i]
                            if np.isnan(rel_mom) or rel_mom <= mom_threshold:
                                armed = False
                                armed_direction = None
                                continue
                        in_position = True
                        armed = False
                        direction = "short_spread"
                        entry_idx = i
                        entry_z_val = z[i]
                elif armed_direction == "long_spread":
                    if z[i] < extreme_z:
                        extreme_z = z[i]
                    if z[i] - extreme_z >= cd:
                        # Momentum filter
                        if mom_a is not None:
                            rel_mom = mom_b[i] - mom_a[i]
                            if np.isnan(rel_mom) or rel_mom <= mom_threshold:
                                armed = False
                                armed_direction = None
                                continue
                        in_position = True
                        armed = False
                        direction = "long_spread"
                        entry_idx = i
                        entry_z_val = z[i]

                # 타임아웃
                if armed and (i - arm_start > arm_timeout):
                    armed = False
                    armed_direction = None

            else:
                # ── FLAT: Hurst 체크 + z 돌파 → ARMED ──
                # v2: Hurst gating
                if self._cfg.use_hurst and h_vals is not None and i < len(h_vals):
                    h_val = h_vals[i]
                    if not np.isnan(h_val) and h_val >= hurst_threshold:
                        continue

                if z[i] >= ez:
                    armed = True
                    armed_direction = "short_spread"
                    arm_start = i
                    extreme_z = z[i]
                elif z[i] <= -ez:
                    armed = True
                    armed_direction = "long_spread"
                    arm_start = i
                    extreme_z = z[i]

        return trades

    # ───────────────────────────────────────────
    # P&L 계산
    # ───────────────────────────────────────────
    def _get_hedge_at(self, idx: int) -> float:
        """idx 시점의 hedge ratio 반환 (Kalman: bar-level, OLS: 현재 값)"""
        if self._kalman_betas is not None:
            return float(self._kalman_betas[idx])
        return self._hedge

    def _calc_gross_return(
        self, entry_idx: int, exit_idx: int, direction: str
    ) -> float:
        """
        Beta-neutral 수익률.
        배분: $W on A, $W*|β| on B → 총 노출 = W*(1+|β|)
        short_spread: short A, long B → return = (-r_a + |β|*r_b) / (1 + |β|)
        long_spread:  long A, short B → return = (r_a - |β|*r_b) / (1 + |β|)
        """
        pa_entry = self._pa_full.iloc[entry_idx]
        pa_exit = self._pa_full.iloc[exit_idx]
        pb_entry = self._pb_full.iloc[entry_idx]
        pb_exit = self._pb_full.iloc[exit_idx]

        r_a = (pa_exit - pa_entry) / pa_entry
        r_b = (pb_exit - pb_entry) / pb_entry

        beta = abs(self._get_hedge_at(entry_idx))
        denom = 1.0 + beta

        if direction == "short_spread":
            return (-r_a + beta * r_b) / denom
        else:
            return (r_a - beta * r_b) / denom

    def _calc_funding_cost(self, entry_idx: int, exit_idx: int) -> float:
        """
        펀딩레이트 비용 (보유 기간 기반).
        양방향 포지션이므로 각 leg에서 펀딩을 지불/수취.
        보수적 추정: 두 코인의 펀딩레이트 차이만큼 순비용 발생.
        기본 모델: 2 legs x funding_rate_8h x funding_periods
        """
        if not self._cfg.use_funding:
            return 0.0
        holding_hours = exit_idx - entry_idx  # 1h봉 = 1시간
        funding_periods = holding_hours / 8.0
        # 양방향 포지션: 두 leg 모두 비용 (보수적 추정)
        return 2 * self._cfg.funding_rate_8h * funding_periods

    # ───────────────────────────────────────────
    # 리포트 생성
    # ───────────────────────────────────────────
    def _build_report(self, trades: list[Trade]) -> BacktestReport:
        if not trades:
            return BacktestReport(
                total_trades=0,
                win_rate=0.0,
                cumulative_return=0.0,
                cagr=0.0,
                max_drawdown=0.0,
                ev_per_trade=0.0,
                sharpe_ratio=0.0,
            )

        net_returns = [t.net_return for t in trades]
        wins = sum(1 for r in net_returns if r > 0)

        # 누적 수익률 (복리)
        equity = [1.0]
        for r in net_returns:
            equity.append(equity[-1] * (1 + r))

        cum_return = equity[-1] / equity[0] - 1

        # CAGR (1h 봉 기준)
        total_bars = trades[-1].exit_idx - trades[0].entry_idx
        hours = total_bars
        years = hours / 8760 if hours > 0 else 1
        cagr = (equity[-1] ** (1 / years)) - 1 if years > 0 else 0.0

        # MDD
        eq_series = np.array(equity)
        running_max = np.maximum.accumulate(eq_series)
        drawdowns = (eq_series - running_max) / running_max
        mdd = float(drawdowns.min())

        # Sharpe Ratio (annualized)
        ret_arr = np.array(net_returns)
        if len(ret_arr) > 1 and ret_arr.std() > 0 and hours > 0:
            avg_trade_hours = hours / len(ret_arr)
            trades_per_year = 8760 / avg_trade_hours
            sharpe = float(ret_arr.mean() / ret_arr.std()) * np.sqrt(trades_per_year)
        else:
            sharpe = 0.0

        return BacktestReport(
            total_trades=len(trades),
            win_rate=wins / len(trades),
            cumulative_return=cum_return,
            cagr=cagr,
            max_drawdown=mdd,
            ev_per_trade=float(np.mean(net_returns)),
            sharpe_ratio=round(sharpe, 4),
            trades=trades,
        )

    # ───────────────────────────────────────────
    # 접근자
    # ───────────────────────────────────────────
    @property
    def hedge_ratio(self) -> float:
        return self._hedge

    @property
    def spread(self) -> pd.Series:
        return self._spread

    @property
    def zscore(self) -> pd.Series:
        return self._zscore

    @property
    def hurst_series(self) -> pd.Series:
        return self._hurst_series

    @property
    def train_end(self) -> int:
        return self._train_end
