"""
모듈 1 – Pair Screener (v2)
바이낸스 선물 Top-N 코인의 공적분 기반 페어를 스크리닝한다.

핵심 흐름:
  1. 상위 N 심볼 가져오기
  2. 6개월 1H OHLCV 수집 → 종가(close) 시계열
  3. 모든 조합(C(N,2)) 에 대해 Engle-Granger 공적분 검정
  4. p-value < threshold 인 쌍만 필터
  5. 반감기(half-life) 범위 필터 → 상위 K개 추출
  6. v2: Hurst, HL 안정성, 변동성 비율 필터 추가
  7. pairs_universe.csv 저장
"""
from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config.settings import ScreenerConfig, BacktestConfig, ExchangeConfig
from utils.exchange import BinanceFuturesClient
from utils.statistics import (
    calc_hedge_ratio,
    calc_halflife,
    calc_spread,
    calc_hurst_exponent,
    calc_rolling_volatility,
    engle_granger_coint,
)

logger = logging.getLogger(__name__)


@dataclass
class PairCandidate:
    coin_a: str
    coin_b: str
    pvalue: float
    halflife: float
    correlation: float
    hedge_ratio: float
    # v2 추가 필드
    hurst: float = 0.5
    halflife_cov: float = 0.0
    vol_ratio: float = 1.0
    score: float = 0.0


class PairScreener:
    """과거 데이터 기반 공적분 페어 탐색기 (v2: Hurst, HL CoV, Vol Ratio 필터)"""

    def __init__(
        self,
        exchange_cfg: ExchangeConfig,
        screener_cfg: ScreenerConfig,
        backtest_cfg: BacktestConfig | None = None,
    ) -> None:
        self._client = BinanceFuturesClient(exchange_cfg)
        self._cfg = screener_cfg
        # 비용 계산용 (스프레드 진폭 필터)
        if backtest_cfg is None:
            backtest_cfg = BacktestConfig()
        self._round_trip_cost = (
            2 * backtest_cfg.maker_fee + 2 * backtest_cfg.taker_fee + 4 * backtest_cfg.slippage
        )

    # ───────────────────────────────────────────
    # public
    # ───────────────────────────────────────────
    def run(self, output_path: str = "data/pairs_universe.csv") -> pd.DataFrame:
        symbols = self._client.fetch_top_symbols(self._cfg.top_n_coins)
        logger.info("Fetched %d symbols", len(symbols))

        closes = self._collect_closes(symbols)
        logger.info("Close prices shape: %s", closes.shape)

        candidates = self._screen_pairs(closes)
        df = self._to_dataframe(candidates)

        df.to_csv(output_path, index=False)
        logger.info("Saved %d pairs → %s", len(df), output_path)
        return df

    # ───────────────────────────────────────────
    # private
    # ───────────────────────────────────────────
    def _collect_closes(self, symbols: list[str]) -> pd.DataFrame:
        since_ms = int(
            (time.time() - self._cfg.lookback_days * 86400) * 1000
        )
        frames: dict[str, pd.Series] = {}
        for i, sym in enumerate(symbols):
            try:
                ohlcv = self._client.fetch_ohlcv(
                    sym,
                    timeframe=self._cfg.timeframe,
                    since_ms=since_ms,
                )
                frames[sym] = ohlcv["close"]
                logger.info("[%d/%d] %s  (%d bars)", i + 1, len(symbols), sym, len(ohlcv))
            except Exception as e:
                logger.warning("Skip %s: %s", sym, e)
        df = pd.DataFrame(frames)
        df = df.ffill().dropna()  # forward-fill 후 선행 NaN 행 제거
        logger.info("Coins retained after ffill: %d", df.shape[1])
        return df

    def _calc_halflife_cov(self, spread: pd.Series) -> float:
        """서브윈도우 HL의 Coefficient of Variation 계산."""
        n = len(spread)
        n_windows = self._cfg.halflife_cov_windows
        sub_len = n // n_windows
        if sub_len < 30:
            return 0.0

        hls = []
        for w in range(n_windows):
            start = w * sub_len
            end = start + sub_len
            hl = calc_halflife(spread.iloc[start:end])
            if np.isfinite(hl) and hl > 0:
                hls.append(hl)

        if len(hls) < 2:
            return 0.0

        arr = np.array(hls)
        mean_hl = arr.mean()
        if mean_hl == 0:
            return 0.0
        return float(arr.std(ddof=1) / mean_hl)

    def _screen_pairs(self, closes: pd.DataFrame) -> list[PairCandidate]:
        symbols = closes.columns.tolist()
        pairs = list(itertools.combinations(symbols, 2))
        logger.info("Testing %d combinations …", len(pairs))

        candidates: list[PairCandidate] = []
        # 필터별 통계
        flt_coint = flt_hl = flt_amp = flt_hurst = flt_hlcov = flt_vol = 0
        for i, (a, b) in enumerate(pairs):
            if (i + 1) % 500 == 0:
                logger.info("  progress: %d / %d", i + 1, len(pairs))
            try:
                y, x = closes[a], closes[b]
                _, pvalue = engle_granger_coint(y, x)
                if pvalue >= self._cfg.coint_pvalue_threshold:
                    flt_coint += 1
                    continue

                hedge = calc_hedge_ratio(y, x)
                spread = calc_spread(y, x, hedge)
                hl = calc_halflife(spread)

                if not (self._cfg.min_halflife <= hl <= self._cfg.max_halflife):
                    flt_hl += 1
                    continue

                # 스프레드 진폭 필터: 비용 대비 충분한 변동성이 있는지 확인
                spread_std_pct = float(spread.std() / y.mean())
                min_amplitude = self._round_trip_cost * self._cfg.min_spread_amplitude
                if spread_std_pct < min_amplitude:
                    flt_amp += 1
                    continue

                # ── v2 필터 1: Hurst exponent ──
                hurst = calc_hurst_exponent(spread)
                if hurst > self._cfg.max_hurst:
                    flt_hurst += 1
                    continue

                # ── v2 필터 2: Half-life 안정성 (CoV) ──
                hl_cov = self._calc_halflife_cov(spread)
                if hl_cov > self._cfg.max_halflife_cov:
                    flt_hlcov += 1
                    continue

                # ── v2 필터 3: 변동성 비율 ──
                vol_a = calc_rolling_volatility(y, window=168)
                vol_b = calc_rolling_volatility(x, window=168)
                mean_vol_a = float(vol_a.dropna().mean())
                mean_vol_b = float(vol_b.dropna().mean())
                if mean_vol_a > 0 and mean_vol_b > 0:
                    vol_ratio = max(mean_vol_a, mean_vol_b) / min(mean_vol_a, mean_vol_b)
                else:
                    vol_ratio = 1.0
                if vol_ratio > self._cfg.max_volatility_ratio:
                    flt_vol += 1
                    continue

                corr = float(np.corrcoef(y.values, x.values)[0, 1])

                # Composite score: (1 - hurst) * (1 / hl_cov) * (1 / hl)
                hl_cov_safe = max(hl_cov, 0.01)  # 0 나눗셈 방지
                score = (1 - hurst) * (1 / hl_cov_safe) * (1 / hl)

                candidates.append(
                    PairCandidate(
                        coin_a=a,
                        coin_b=b,
                        pvalue=round(pvalue, 6),
                        halflife=round(hl, 2),
                        correlation=round(corr, 4),
                        hedge_ratio=round(hedge, 6),
                        hurst=round(hurst, 4),
                        halflife_cov=round(hl_cov, 4),
                        vol_ratio=round(vol_ratio, 2),
                        score=round(score, 6),
                    )
                )
            except Exception as e:
                logger.debug("Pair (%s, %s) error: %s", a, b, e)

        logger.info(
            "Filter stats: coint=%d, halflife=%d, amplitude=%d, "
            "hurst=%d, hl_cov=%d, vol_ratio=%d → passed=%d",
            flt_coint, flt_hl, flt_amp, flt_hurst, flt_hlcov, flt_vol,
            len(candidates),
        )

        # v2: composite score 내림차순 정렬 → 상위 K개
        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[: self._cfg.top_pairs]

    @staticmethod
    def _to_dataframe(candidates: list[PairCandidate]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Coin_A": c.coin_a,
                    "Coin_B": c.coin_b,
                    "P_value": c.pvalue,
                    "Half_life": c.halflife,
                    "Correlation": c.correlation,
                    "Hedge_Ratio": c.hedge_ratio,
                    "Hurst": c.hurst,
                    "HL_CoV": c.halflife_cov,
                    "Vol_Ratio": c.vol_ratio,
                    "Score": c.score,
                }
                for c in candidates
            ]
        )
