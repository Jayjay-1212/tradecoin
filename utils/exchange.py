"""
CCXT 래퍼 – 동기/비동기 공통 인터페이스
CoinGecko 시가총액 기반 Top-N 선정 + 바이낸스 선물 교차 필터
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import ccxt
import ccxt.async_support as ccxt_async
import pandas as pd
import requests

from config.settings import ExchangeConfig

logger = logging.getLogger(__name__)


class BinanceFuturesClient:
    """동기 클라이언트 – 데이터 수집, 스크리닝용"""

    def __init__(self, config: ExchangeConfig) -> None:
        self._exchange = ccxt.binance(
            {
                "apiKey": config.api_key,
                "secret": config.api_secret,
                "options": {"defaultType": "future"},
                "enableRateLimit": True,
            }
        )
        if config.sandbox:
            self._exchange.set_sandbox_mode(True)

    # 스테이블코인 / 페깅 토큰 / 비암호화폐 – 페어 트레이딩 대상에서 제외
    _EXCLUDED = {
        # 스테이블코인
        "USDT", "USDC", "BUSD", "DAI", "TUSD", "FDUSD", "USDP",
        "USDD", "FRAX", "LUSD", "GUSD", "PYUSD", "EURC", "EUR",
        "UST", "USTC",
        # 실물 자산 토큰화
        "XAU", "XAG", "PAXG",
        # 주식 토큰화
        "TSLA",
    }

    # 바이낸스 선물 특수 심볼 → CoinGecko 심볼 매핑
    _BINANCE_TO_GECKO = {
        "1000PEPE": "PEPE",
        "1000SHIB": "SHIB",
        "1000FLOKI": "FLOKI",
        "1000LUNC": "LUNC",
        "1000BONK": "BONK",
        "1000SATS": "SATS",
        "1000RATS": "RATS",
        "1000CAT": "CAT",
        "1000CHEEMS": "CHEEMS",
        "1000WHY": "WHY",
        "1000X": "X",
    }

    # ── CoinGecko 시가총액 Top-N 조회 ──────────
    @staticmethod
    def _fetch_coingecko_top(n: int = 200) -> dict[str, int]:
        """
        CoinGecko에서 시가총액 기준 상위 N개 코인의
        {SYMBOL(upper): market_cap_rank} 딕셔너리를 반환한다.
        무료 API이므로 페이지당 250개, rate limit 주의.
        """
        url = "https://api.coingecko.com/api/v3/coins/markets"
        result: dict[str, int] = {}
        per_page = 250
        pages = (n + per_page - 1) // per_page

        for page in range(1, pages + 1):
            params = {
                "vs_currency": "usd",
                "order": "market_cap_desc",
                "per_page": per_page,
                "page": page,
            }
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            for coin in resp.json():
                sym = coin["symbol"].upper()
                rank = coin.get("market_cap_rank")
                if rank is not None and sym not in result:
                    result[sym] = rank
            time.sleep(1.5)  # rate limit 준수

        logger.info("CoinGecko: fetched %d coins by market cap", len(result))
        return result

    # ── 상위 N 코인 심볼 조회 (시가총액 기준) ──
    def fetch_top_symbols(
        self,
        n: int = 100,
        min_bars: int = 4320,
    ) -> list[str]:
        """
        1) CoinGecko 시가총액 상위 코인 가져오기
        2) 바이낸스 USDT-M 선물에 존재하는 심볼만 필터
        3) 스테이블코인/실물자산 제외
        4) 최소 상장 기간(min_bars) 미만인 코인 제외
        5) 시가총액 순으로 상위 n개 반환
        """
        # 1) CoinGecko 시가총액 순위
        gecko_ranks = self._fetch_coingecko_top(300)

        # 2) 바이낸스 선물 심볼 목록
        self._exchange.load_markets()
        futures_symbols: dict[str, str] = {}  # {GECKO_SYMBOL: CCXT_SYMBOL}
        for sym in self._exchange.symbols:
            if not sym.endswith(":USDT"):
                continue
            base = sym.split("/")[0]
            if base in self._EXCLUDED:
                continue
            # 바이낸스 특수 접두어 → CoinGecko 심볼로 변환
            gecko_key = self._BINANCE_TO_GECKO.get(base, base)
            futures_symbols[gecko_key] = sym

        # 3) 교차: CoinGecko에 존재 + 바이낸스 선물에 존재
        matched: list[tuple[int, str]] = []  # (rank, ccxt_symbol)
        for gecko_sym, rank in gecko_ranks.items():
            if gecko_sym in futures_symbols:
                matched.append((rank, futures_symbols[gecko_sym]))

        matched.sort(key=lambda x: x[0])
        logger.info(
            "Matched %d coins (CoinGecko x Binance Futures)", len(matched)
        )

        # 4) 최소 상장 기간 필터 – 6개월(4320 1H봉) 이상 데이터 존재 확인
        since_ms = int((time.time() - 180 * 86400) * 1000)
        filtered: list[str] = []

        for rank, sym in matched:
            if len(filtered) >= n:
                break
            try:
                candles = self._exchange.fetch_ohlcv(
                    sym, timeframe="1h", since=since_ms, limit=10,
                )
                if not candles:
                    logger.debug("Skip %s: no candles", sym)
                    continue
                first_ts = candles[0][0]
                # 첫 봉이 6개월 전 시점과 7일 이내여야 "충분한 데이터"로 간주
                if first_ts > since_ms + 7 * 86400 * 1000:
                    base = sym.split("/")[0]
                    logger.info(
                        "Skip %s (rank %d): listed < 6 months", base, rank
                    )
                    continue
                filtered.append(sym)
                base = sym.split("/")[0]
                logger.info(
                    "[%d/%d] rank %3d  %s", len(filtered), n, rank, base
                )
            except Exception as e:
                logger.debug("Skip %s: %s", sym, e)

        return filtered

    # ── OHLCV 수집 ────────────────────────────
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1h",
        since_ms: Optional[int] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """
        바이낸스 페이지네이션을 처리하여 전체 기간의
        OHLCV DataFrame 을 반환한다.
        """
        all_candles: list[list] = []
        while True:
            candles = self._exchange.fetch_ohlcv(
                symbol, timeframe=timeframe, since=since_ms, limit=limit
            )
            if not candles:
                break
            all_candles.extend(candles)
            since_ms = candles[-1][0] + 1  # 다음 시작 timestamp
            if len(candles) < limit:
                break

        df = pd.DataFrame(
            all_candles,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        df = df[~df.index.duplicated(keep="last")]
        return df


class AsyncBinanceFuturesClient:
    """비동기 클라이언트 – 라이브 트레이딩 주문 전용"""

    def __init__(self, config: ExchangeConfig) -> None:
        self._config = config
        self._exchange: Optional[ccxt_async.binance] = None

    async def _ensure_exchange(self) -> ccxt_async.binance:
        if self._exchange is None:
            self._exchange = ccxt_async.binance(
                {
                    "apiKey": self._config.api_key,
                    "secret": self._config.api_secret,
                    "options": {"defaultType": "future"},
                    "enableRateLimit": True,
                }
            )
            if self._config.sandbox:
                self._exchange.set_sandbox_mode(True)
        return self._exchange

    async def place_market_order(
        self,
        symbol: str,
        side: str,       # "buy" | "sell"
        amount: float,
    ) -> dict:
        ex = await self._ensure_exchange()
        order = await ex.create_order(
            symbol=symbol,
            type="market",
            side=side,
            amount=amount,
        )
        logger.info("Order placed: %s %s %.6f %s", side, symbol, amount, order["id"])
        return order

    async def close(self) -> None:
        if self._exchange:
            await self._exchange.close()
            self._exchange = None
