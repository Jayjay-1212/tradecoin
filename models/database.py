"""
SQLite 비동기 DB – Watchlist 및 포지션 관리
"""
from __future__ import annotations

import aiosqlite
import logging

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS watchlist (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    coin_a      TEXT NOT NULL,
    coin_b      TEXT NOT NULL,
    hedge_ratio REAL NOT NULL,
    lookback    INTEGER NOT NULL DEFAULT 60,
    entry_z     REAL NOT NULL DEFAULT 2.0,
    exit_z      REAL NOT NULL DEFAULT 0.0,
    stop_z      REAL NOT NULL DEFAULT 3.5,
    active      INTEGER NOT NULL DEFAULT 1,
    UNIQUE(coin_a, coin_b)
);

CREATE TABLE IF NOT EXISTS positions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    watchlist_id  INTEGER NOT NULL REFERENCES watchlist(id),
    side          TEXT NOT NULL,       -- 'long_A_short_B' | 'short_A_long_B'
    qty_a         REAL NOT NULL,
    qty_b         REAL NOT NULL,
    entry_price_a REAL NOT NULL,
    entry_price_b REAL NOT NULL,
    entry_z_val   REAL NOT NULL,
    opened_at     TEXT NOT NULL,
    closed_at     TEXT,
    exit_price_a  REAL,
    exit_price_b  REAL,
    pnl           REAL
);
"""


class Database:
    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self._conn = await aiosqlite.connect(self._db_path)
        await self._conn.executescript(SCHEMA)
        await self._conn.commit()
        logger.info("DB connected: %s", self._db_path)

    async def close(self) -> None:
        if self._conn:
            await self._conn.close()

    # ── Watchlist CRUD ─────────────────────────
    async def add_to_watchlist(
        self,
        coin_a: str,
        coin_b: str,
        hedge_ratio: float,
        lookback: int = 60,
        entry_z: float = 2.0,
        exit_z: float = 0.0,
        stop_z: float = 3.5,
    ) -> int:
        cursor = await self._conn.execute(
            """INSERT OR REPLACE INTO watchlist
               (coin_a, coin_b, hedge_ratio, lookback, entry_z, exit_z, stop_z, active)
               VALUES (?, ?, ?, ?, ?, ?, ?, 1)""",
            (coin_a, coin_b, hedge_ratio, lookback, entry_z, exit_z, stop_z),
        )
        await self._conn.commit()
        return cursor.lastrowid

    async def get_active_watchlist(self) -> list[dict]:
        cursor = await self._conn.execute(
            "SELECT * FROM watchlist WHERE active = 1"
        )
        cols = [d[0] for d in cursor.description]
        rows = await cursor.fetchall()
        return [dict(zip(cols, row)) for row in rows]

    # ── Position CRUD ──────────────────────────
    async def open_position(self, **kwargs) -> int:
        cursor = await self._conn.execute(
            """INSERT INTO positions
               (watchlist_id, side, qty_a, qty_b,
                entry_price_a, entry_price_b, entry_z_val, opened_at)
               VALUES (:watchlist_id, :side, :qty_a, :qty_b,
                       :entry_price_a, :entry_price_b, :entry_z_val, :opened_at)""",
            kwargs,
        )
        await self._conn.commit()
        return cursor.lastrowid

    async def close_position(self, pos_id: int, **kwargs) -> None:
        await self._conn.execute(
            """UPDATE positions
               SET closed_at = :closed_at,
                   exit_price_a = :exit_price_a,
                   exit_price_b = :exit_price_b,
                   pnl = :pnl
               WHERE id = :id""",
            {**kwargs, "id": pos_id},
        )
        await self._conn.commit()

    async def get_open_positions(self, watchlist_id: int) -> list[dict]:
        cursor = await self._conn.execute(
            "SELECT * FROM positions WHERE watchlist_id = ? AND closed_at IS NULL",
            (watchlist_id,),
        )
        cols = [d[0] for d in cursor.description]
        rows = await cursor.fetchall()
        return [dict(zip(cols, row)) for row in rows]
