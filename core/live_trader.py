"""
모듈 3 – Live Trading Bot
Watchlist DB의 활성 페어에 대해 실시간 Z-score 를 모니터링하고
진입/청산 조건 충족 시 CCXT 비동기 주문을 실행한다.

핵심 구성요소:
  - PriceBuffer   : 봉 단위 종가 링버퍼 → 롤링 Z-score 계산
  - PairMonitor   : 단일 페어의 가격 수신 + 시그널 판단
  - LiveTrader    : 전체 Watchlist 오케스트레이션
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import websockets

from config.settings import LiveConfig, ExchangeConfig
from models.database import Database
from utils.exchange import AsyncBinanceFuturesClient

logger = logging.getLogger(__name__)

BINANCE_WS_BASE = "wss://fstream.binance.com/ws"


# ──────────────────────────────────────────────
# 가격 링버퍼 + Z-score 계산
# ──────────────────────────────────────────────
class PriceBuffer:
    """고정 크기 deque 에 종가를 저장하고 실시간 Z-score 반환"""

    def __init__(self, maxlen: int) -> None:
        self._buf: deque[float] = deque(maxlen=maxlen)

    def append(self, price: float) -> None:
        self._buf.append(price)

    @property
    def ready(self) -> bool:
        return len(self._buf) == self._buf.maxlen

    @property
    def values(self) -> np.ndarray:
        return np.array(self._buf)


def realtime_zscore(
    buf_a: PriceBuffer,
    buf_b: PriceBuffer,
    hedge_ratio: float,
) -> Optional[float]:
    """
    실시간 Z-score 계산:
      spread = price_a - hedge_ratio * price_b
      z = (spread[-1] - mean(spread)) / std(spread)
    """
    if not (buf_a.ready and buf_b.ready):
        return None
    spread = buf_a.values - hedge_ratio * buf_b.values
    mu = spread.mean()
    sigma = spread.std(ddof=1)
    if sigma < 1e-12:
        return None
    return float((spread[-1] - mu) / sigma)


# ──────────────────────────────────────────────
# 단일 페어 모니터
# ──────────────────────────────────────────────
class PairMonitor:
    """
    한 쌍의 코인에 대해:
      - 가격 버퍼 관리
      - 진입/청산 시그널 판정
      - 주문 실행 위임
    """

    def __init__(
        self,
        pair_info: dict,          # watchlist row
        exchange: AsyncBinanceFuturesClient,
        db: Database,
        cfg: LiveConfig,
    ) -> None:
        self._pair = pair_info
        self._ex = exchange
        self._db = db
        self._cfg = cfg

        self._buf_a = PriceBuffer(maxlen=cfg.lookback_window)
        self._buf_b = PriceBuffer(maxlen=cfg.lookback_window)
        self._position: Optional[dict] = None  # DB position row

    # ── 가격 갱신 ──────────────────────────────
    def update_price(self, symbol: str, price: float) -> None:
        if symbol == self._pair["coin_a"]:
            self._buf_a.append(price)
        elif symbol == self._pair["coin_b"]:
            self._buf_b.append(price)

    # ── 시그널 평가 ────────────────────────────
    async def evaluate(self) -> None:
        z = realtime_zscore(
            self._buf_a,
            self._buf_b,
            self._pair["hedge_ratio"],
        )
        if z is None:
            return

        entry_z = self._pair.get("entry_z", self._cfg.entry_z)
        exit_z = self._pair.get("exit_z", self._cfg.exit_z)
        stop_z = self._pair.get("stop_z", self._cfg.stop_z)

        if self._position is None:
            # ── 진입 ──
            if z >= entry_z:
                await self._enter("short_spread", z)
            elif z <= -entry_z:
                await self._enter("long_spread", z)
        else:
            # ── 청산 ──
            side = self._position["side"]
            if side == "short_spread":
                if z <= exit_z or z >= stop_z:
                    await self._exit(z)
            else:  # long_spread
                if z >= -exit_z or z <= -stop_z:
                    await self._exit(z)

    # ── 진입 주문 ──────────────────────────────
    async def _enter(self, direction: str, z_val: float) -> None:
        price_a = self._buf_a.values[-1]
        price_b = self._buf_b.values[-1]

        # Beta-neutral: $W on A, $W*|β| on B
        beta = abs(self._pair["hedge_ratio"])
        size_usd = self._cfg.order_size_usd
        usd_a = size_usd / (1.0 + beta)      # A-leg 달러 배분
        usd_b = size_usd * beta / (1.0 + beta)  # B-leg 달러 배분
        qty_a = usd_a / price_a
        qty_b = usd_b / price_b

        coin_a = self._pair["coin_a"]
        coin_b = self._pair["coin_b"]

        if direction == "short_spread":
            # short A, long B
            tasks = [
                self._ex.place_market_order(coin_a, "sell", qty_a),
                self._ex.place_market_order(coin_b, "buy", qty_b),
            ]
        else:
            tasks = [
                self._ex.place_market_order(coin_a, "buy", qty_a),
                self._ex.place_market_order(coin_b, "sell", qty_b),
            ]

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                logger.error("Order failed: %s", r)
                return

        pos_id = await self._db.open_position(
            watchlist_id=self._pair["id"],
            side=direction,
            qty_a=qty_a,
            qty_b=qty_b,
            entry_price_a=price_a,
            entry_price_b=price_b,
            entry_z_val=z_val,
            opened_at=datetime.now(timezone.utc).isoformat(),
        )
        self._position = {
            "id": pos_id, "side": direction,
            "qty_a": qty_a, "qty_b": qty_b,
            "entry_price_a": price_a, "entry_price_b": price_b,
        }
        logger.info(
            "ENTERED %s | %s/%s | z=%.3f | qty_a=%.6f qty_b=%.6f",
            direction, coin_a, coin_b, z_val, qty_a, qty_b,
        )

    # ── 청산 주문 ──────────────────────────────
    async def _exit(self, z_val: float) -> None:
        coin_a = self._pair["coin_a"]
        coin_b = self._pair["coin_b"]
        pos = self._position
        direction = pos["side"]

        if direction == "short_spread":
            # close: buy A, sell B
            tasks = [
                self._ex.place_market_order(coin_a, "buy", pos["qty_a"]),
                self._ex.place_market_order(coin_b, "sell", pos["qty_b"]),
            ]
        else:
            tasks = [
                self._ex.place_market_order(coin_a, "sell", pos["qty_a"]),
                self._ex.place_market_order(coin_b, "buy", pos["qty_b"]),
            ]

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                logger.error("Close order failed: %s", r)
                return

        exit_a = self._buf_a.values[-1]
        exit_b = self._buf_b.values[-1]
        pnl = self._calc_pnl(pos, exit_a, exit_b)

        await self._db.close_position(
            pos["id"],
            closed_at=datetime.now(timezone.utc).isoformat(),
            exit_price_a=exit_a,
            exit_price_b=exit_b,
            pnl=pnl,
        )
        logger.info(
            "EXITED  %s | %s/%s | z=%.3f | PnL=%.4f",
            direction, coin_a, coin_b, z_val, pnl,
        )
        self._position = None

    @staticmethod
    def _calc_pnl(pos: dict, exit_a: float, exit_b: float) -> float:
        """실현 PnL (달러) – beta-neutral 기준"""
        entry_a = pos.get("entry_price_a", exit_a)
        entry_b = pos.get("entry_price_b", exit_b)
        qty_a = pos["qty_a"]
        qty_b = pos["qty_b"]
        side = pos["side"]

        if side == "short_spread":
            # short A, long B
            pnl_a = (entry_a - exit_a) * qty_a   # short profit
            pnl_b = (exit_b - entry_b) * qty_b    # long profit
        else:
            # long A, short B
            pnl_a = (exit_a - entry_a) * qty_a    # long profit
            pnl_b = (entry_b - exit_b) * qty_b    # short profit

        return pnl_a + pnl_b


# ──────────────────────────────────────────────
# 오케스트레이터
# ──────────────────────────────────────────────
class LiveTrader:
    """
    Watchlist 전체를 관리하며
    Binance WebSocket → 가격 갱신 → 시그널 평가 루프를 운영한다.
    """

    def __init__(
        self,
        exchange_cfg: ExchangeConfig,
        live_cfg: LiveConfig,
        db: Database,
    ) -> None:
        self._exchange = AsyncBinanceFuturesClient(exchange_cfg)
        self._cfg = live_cfg
        self._db = db
        self._monitors: dict[int, PairMonitor] = {}
        self._symbol_to_monitors: dict[str, list[PairMonitor]] = {}

    async def start(self) -> None:
        watchlist = await self._db.get_active_watchlist()
        if not watchlist:
            logger.warning("Watchlist is empty. Nothing to monitor.")
            return

        for row in watchlist:
            mon = PairMonitor(row, self._exchange, self._db, self._cfg)
            self._monitors[row["id"]] = mon
            for sym in (row["coin_a"], row["coin_b"]):
                self._symbol_to_monitors.setdefault(sym, []).append(mon)

        symbols = list(self._symbol_to_monitors.keys())
        logger.info("Monitoring %d pairs (%d symbols)", len(watchlist), len(symbols))

        try:
            await self._ws_loop(symbols)
        finally:
            await self._exchange.close()

    async def _ws_loop(self, symbols: list[str]) -> None:
        """
        Binance Combined Stream 으로 markPrice 구독.
        심볼 형식 변환: 'BTC/USDT:USDT' → 'btcusdt'
        """
        streams = []
        sym_map: dict[str, str] = {}
        for sym in symbols:
            base = sym.split("/")[0].lower() + "usdt"
            stream_name = f"{base}@markPrice@1s"
            streams.append(stream_name)
            sym_map[base.upper()] = sym

        url = f"{BINANCE_WS_BASE}/{'/'.join(streams)}"

        while True:
            try:
                async with websockets.connect(url) as ws:
                    logger.info("WebSocket connected")
                    async for raw in ws:
                        data = json.loads(raw)
                        await self._handle_ws_message(data, sym_map)
            except (websockets.ConnectionClosed, ConnectionError) as e:
                logger.warning("WS disconnected: %s – reconnecting …", e)
                await asyncio.sleep(self._cfg.ws_reconnect_delay)

    async def _handle_ws_message(
        self, data: dict, sym_map: dict[str, str]
    ) -> None:
        stream = data.get("stream", "")
        payload = data.get("data", data)
        ws_symbol = payload.get("s", "")  # e.g. "BTCUSDT"

        ccxt_symbol = sym_map.get(ws_symbol)
        if ccxt_symbol is None:
            return

        price = float(payload.get("p", 0))
        if price <= 0:
            return

        monitors = self._symbol_to_monitors.get(ccxt_symbol, [])
        for mon in monitors:
            mon.update_price(ccxt_symbol, price)
            await mon.evaluate()
