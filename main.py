"""
Pairs Trading System -- CLI (v2)
사용법:
  python main.py screen                    # 페어 스크리닝
  python main.py backtest COIN_A COIN_B    # 백테스트 (Walk-Forward + Grid Search)
  python main.py trade                     # 라이브 봇 실행
  python main.py add COIN_A COIN_B 1.05    # Watchlist 추가 (hedge_ratio)
  python main.py paper                     # Paper Trading 실행
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import logging
import sys
import time

import pandas as pd

from config.settings import settings, BacktestConfig, PaperConfig
from core.pair_screener import PairScreener
from core.backtester import Backtester
from core.live_trader import LiveTrader
from core.paper_trader import PaperTrader
from models.database import Database
from utils.exchange import BinanceFuturesClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 1. Screen
# ──────────────────────────────────────────────
def cmd_screen(args: argparse.Namespace) -> None:
    screener = PairScreener(settings.exchange, settings.screener, settings.backtest)
    df = screener.run(output_path="data/pairs_universe.csv")
    print(f"\n[OK] {len(df)} pairs saved to data/pairs_universe.csv")
    print(df.head(20).to_string(index=False))


# ──────────────────────────────────────────────
# 2. Backtest (Walk-Forward + Grid Search)
# ──────────────────────────────────────────────
def cmd_backtest(args: argparse.Namespace) -> None:
    client = BinanceFuturesClient(settings.exchange)
    since_ms = int((time.time() - settings.screener.lookback_days * 86400) * 1000)

    logger.info("Fetching %s …", args.coin_a)
    df_a = client.fetch_ohlcv(args.coin_a, "1h", since_ms=since_ms)
    logger.info("Fetching %s …", args.coin_b)
    df_b = client.fetch_ohlcv(args.coin_b, "1h", since_ms=since_ms)

    # 인덱스 교집합
    idx = df_a.index.intersection(df_b.index)
    price_a = df_a.loc[idx, "close"]
    price_b = df_b.loc[idx, "close"]

    use_wf = not args.no_walkforward

    # v2: CLI 플래그로 필터 비활성화 (비교용)
    bt_cfg = settings.backtest
    if args.no_kalman:
        bt_cfg = dataclasses.replace(bt_cfg, use_kalman=False)
    if args.no_hurst:
        bt_cfg = dataclasses.replace(bt_cfg, use_hurst=False)
    if args.no_confirm:
        bt_cfg = dataclasses.replace(bt_cfg, confirm_drop=0.0)
    if args.no_coint:
        bt_cfg = dataclasses.replace(bt_cfg, use_coint_check=False)
    if args.no_funding:
        bt_cfg = dataclasses.replace(bt_cfg, use_funding=False)
    if args.funding_rate is not None:
        bt_cfg = dataclasses.replace(bt_cfg, funding_rate_8h=args.funding_rate)
    if args.no_momentum:
        bt_cfg = dataclasses.replace(bt_cfg, use_momentum_filter=False)
    if args.momentum_window is not None:
        bt_cfg = dataclasses.replace(bt_cfg, use_momentum_filter=True, momentum_window=args.momentum_window)

    bt = Backtester(price_a, price_b, bt_cfg, walk_forward=use_wf)

    if use_wf and not args.no_optimize:
        # Rolling Walk-Forward + Grid Search
        cfg = bt_cfg
        train_bars = min(cfg.min_train_bars, len(idx))
        test_bars = len(idx) - train_bars
        print(f"\n── Rolling Walk-Forward Backtest (v2) ──")
        print(f"  Train (init): {train_bars} bars ({train_bars}h)")
        print(f"  Test        : {test_bars} bars ({test_bars}h)")
        print(f"  Refit every : {cfg.refit_interval_bars} bars")
        print(f"  SL cooldown : {cfg.stop_cooldown_bars}h")
        print(f"  Confirm drop: {cfg.confirm_drop} (arm timeout: {cfg.arm_timeout_bars}h)")
        print(f"  Coint check : p<{cfg.coint_check_pvalue} on {cfg.coint_check_window}-bar window")
        # v2 params
        print(f"  Kalman      : {'ON' if cfg.use_kalman else 'OFF'}")
        print(f"  Hurst gate  : H < {cfg.hurst_threshold} (window={cfg.hurst_window})")
        print(f"  Adaptive LB : {'ON' if cfg.adaptive_lookback else 'OFF'} (range={cfg.min_lookback}-{cfg.max_lookback})")
        print(f"  Vol Norm    : {'ON' if cfg.vol_normalize else 'OFF'} (window={cfg.vol_window})")
        print(f"  Funding     : {'ON' if cfg.use_funding else 'OFF'} ({cfg.funding_rate_8h:.4%}/8h/leg)")
        print(f"  Momentum    : {'ON' if cfg.use_momentum_filter else 'OFF'} (window={cfg.momentum_window}, threshold={cfg.momentum_threshold})")
        print(f"  Optimizing parameters on train data...")
        report = bt.run_with_optimized_params()
        print(f"\n── Optimized Parameters (Train) ──")
        for k, v in report.optimized_params.items():
            print(f"  {k}: {v}")
        print(f"\n── Out-of-Sample Results (Rolling) ──")
    else:
        report = bt.run()
        if use_wf:
            print(f"\n── Walk-Forward Backtest (default params) ──")
        else:
            print(f"\n── Full-Sample Backtest ──")

    print(report.summary())


# ──────────────────────────────────────────────
# 3. Add to Watchlist
# ──────────────────────────────────────────────
def cmd_add(args: argparse.Namespace) -> None:
    async def _add():
        db = Database(settings.db_path)
        await db.connect()
        wid = await db.add_to_watchlist(
            coin_a=args.coin_a,
            coin_b=args.coin_b,
            hedge_ratio=args.hedge_ratio,
        )
        await db.close()
        print(f"Added to watchlist (id={wid}): {args.coin_a} / {args.coin_b}")

    asyncio.run(_add())


# ──────────────────────────────────────────────
# 4. Live Trade
# ──────────────────────────────────────────────
def cmd_trade(args: argparse.Namespace) -> None:
    async def _run():
        db = Database(settings.db_path)
        await db.connect()
        trader = LiveTrader(settings.exchange, settings.live, db)
        try:
            await trader.start()
        finally:
            await db.close()

    asyncio.run(_run())


# ──────────────────────────────────────────────
# 5. Paper Trading
# ──────────────────────────────────────────────
def cmd_paper(args: argparse.Namespace) -> None:
    import json as _json

    config_path = args.config
    with open(config_path, "r", encoding="utf-8") as f:
        pairs_data = _json.load(f)
    pairs_config = pairs_data["pairs"]

    paper_cfg = settings.paper
    if args.capital is not None:
        paper_cfg = dataclasses.replace(paper_cfg, initial_capital=args.capital)
    if args.no_hurst:
        paper_cfg = dataclasses.replace(paper_cfg, use_hurst=False)
    if args.no_funding:
        paper_cfg = dataclasses.replace(paper_cfg, use_funding=False)
    if args.funding_rate is not None:
        paper_cfg = dataclasses.replace(paper_cfg, funding_rate_8h=args.funding_rate)
    if args.no_kalman:
        paper_cfg = dataclasses.replace(paper_cfg, use_kalman=False)
    if args.no_coint:
        paper_cfg = dataclasses.replace(paper_cfg, use_coint_check=False)

    trader = PaperTrader(settings.exchange, paper_cfg, pairs_config)
    trader.run(resume=args.resume)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Crypto Pairs Trading Bot (v2)")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("screen", help="Run pair screener")

    bt = sub.add_parser("backtest", help="Backtest a specific pair")
    bt.add_argument("coin_a", help="e.g. BTC/USDT:USDT")
    bt.add_argument("coin_b", help="e.g. ETH/USDT:USDT")
    bt.add_argument(
        "--no-walkforward",
        action="store_true",
        help="Disable walk-forward split (use full sample)",
    )
    bt.add_argument(
        "--no-optimize",
        action="store_true",
        help="Skip grid search optimization (use default params)",
    )
    bt.add_argument(
        "--no-kalman",
        action="store_true",
        help="Disable Kalman Filter hedge ratio (use OLS for comparison)",
    )
    bt.add_argument(
        "--no-hurst",
        action="store_true",
        help="Disable Hurst regime gating (allow entry at any Hurst value)",
    )
    bt.add_argument(
        "--no-confirm",
        action="store_true",
        help="Disable confirmation entry (enter immediately on Z-score breach)",
    )
    bt.add_argument(
        "--no-coint",
        action="store_true",
        help="Disable rolling cointegration check",
    )
    bt.add_argument(
        "--no-funding",
        action="store_true",
        help="Disable funding rate cost model",
    )
    bt.add_argument(
        "--funding-rate",
        type=float,
        default=None,
        help="Funding rate per 8h per leg (default: 0.0001 = 0.01%%)",
    )
    bt.add_argument(
        "--no-momentum",
        action="store_true",
        help="Disable momentum filter",
    )
    bt.add_argument(
        "--momentum-window",
        type=int,
        default=None,
        help="Momentum lookback window in bars (default: 168 = 7d)",
    )

    add = sub.add_parser("add", help="Add pair to watchlist")
    add.add_argument("coin_a")
    add.add_argument("coin_b")
    add.add_argument("hedge_ratio", type=float)

    sub.add_parser("trade", help="Start live trading bot")

    pp = sub.add_parser("paper", help="Run paper trading simulation")
    pp.add_argument(
        "--config",
        default="config/paper_pairs.json",
        help="Path to pairs config JSON (default: config/paper_pairs.json)",
    )
    pp.add_argument(
        "--capital",
        type=float,
        default=None,
        help="Override initial capital",
    )
    pp.add_argument(
        "--no-hurst",
        action="store_true",
        help="Disable Hurst regime gating",
    )
    pp.add_argument(
        "--no-funding",
        action="store_true",
        help="Disable funding rate cost model",
    )
    pp.add_argument(
        "--funding-rate",
        type=float,
        default=None,
        help="Funding rate per 8h per leg (default: 0.0001 = 0.01%%)",
    )
    pp.add_argument(
        "--no-kalman",
        action="store_true",
        help="Disable Kalman Filter hedge ratio",
    )
    pp.add_argument(
        "--no-coint",
        action="store_true",
        help="Disable rolling cointegration check",
    )
    pp.add_argument(
        "--resume",
        action="store_true",
        help="Resume from saved state (data/paper_state.json)",
    )

    args = parser.parse_args()
    commands = {
        "screen": cmd_screen,
        "backtest": cmd_backtest,
        "add": cmd_add,
        "trade": cmd_trade,
        "paper": cmd_paper,
    }
    fn = commands.get(args.command)
    if fn is None:
        parser.print_help()
        sys.exit(1)
    fn(args)


if __name__ == "__main__":
    main()
