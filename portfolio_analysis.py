"""
포트폴리오 분석: 상위 페어 동시 운용 시뮬레이션
각 페어의 개별 트레이드를 시간순 정렬 -> 포트폴리오 에쿼티 곡선 생성
펀딩레이트 비용 ON/OFF 비교 포함
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import time
from typing import NamedTuple

import numpy as np
import pandas as pd

from config.settings import settings, BacktestConfig
from core.backtester import Backtester
from utils.exchange import BinanceFuturesClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class PairResult(NamedTuple):
    pair_name: str
    trades: list  # list of Trade namedtuples
    total_bars: int


def run_single_pair(client, coin_a: str, coin_b: str, bt_cfg: BacktestConfig, since_ms: int) -> PairResult:
    """단일 페어 백테스트 실행 -> 트레이드 리스트 반환"""
    df_a = client.fetch_ohlcv(coin_a, "1h", since_ms=since_ms)
    df_b = client.fetch_ohlcv(coin_b, "1h", since_ms=since_ms)

    idx = df_a.index.intersection(df_b.index)
    price_a = df_a.loc[idx, "close"]
    price_b = df_b.loc[idx, "close"]

    bt = Backtester(price_a, price_b, bt_cfg, walk_forward=True)
    report = bt.run_with_optimized_params()

    pair_name = f"{coin_a.split('/')[0]}/{coin_b.split('/')[0]}"
    return PairResult(
        pair_name=pair_name,
        trades=report.trades if hasattr(report, 'trades') else [],
        total_bars=len(idx),
    )


def backtest_pairs(pairs, bt_cfg, client, since_ms):
    """Run backtests for all pairs, return results dict."""
    pair_results = {}
    for coin_a, coin_b in pairs:
        pair_name = f"{coin_a.split('/')[0]}/{coin_b.split('/')[0]}"
        logger.info("Backtesting %s ...", pair_name)

        df_a = client.fetch_ohlcv(coin_a, "1h", since_ms=since_ms)
        df_b = client.fetch_ohlcv(coin_b, "1h", since_ms=since_ms)

        idx = df_a.index.intersection(df_b.index)
        price_a = df_a.loc[idx, "close"]
        price_b = df_b.loc[idx, "close"]

        bt = Backtester(price_a, price_b, bt_cfg, walk_forward=True)
        report = bt.run_with_optimized_params()

        pair_results[pair_name] = {
            "trades": report.total_trades,
            "return": report.cumulative_return,
            "sharpe": report.sharpe_ratio,
            "mdd": report.max_drawdown,
            "win_rate": report.win_rate,
            "ev_per_trade": report.ev_per_trade,
        }
    return pair_results


def print_results(pair_results, label, n_pairs, oos_months=4):
    """Print portfolio results."""
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")

    print("\n-- Individual Pair Results --")
    total_trades = 0
    weighted_returns = []
    for name, r in pair_results.items():
        print(f"  {name:15s} | {r['trades']:3d} trades | "
              f"Return: {r['return']:+8.2%} | Sharpe: {r['sharpe']:6.2f} | "
              f"MDD: {r['mdd']:7.2%} | WR: {r['win_rate']:5.1%}")
        total_trades += r["trades"]
        weighted_returns.append(r["return"])

    weight = 1.0 / n_pairs
    portfolio_return = sum(r * weight for r in weighted_returns)
    portfolio_mdd = sum(r["mdd"] * weight for r in pair_results.values())
    avg_sharpe = np.mean([r["sharpe"] for r in pair_results.values()])
    avg_wr = np.mean([r["win_rate"] for r in pair_results.values()])
    avg_ev = np.mean([r["ev_per_trade"] for r in pair_results.values()])

    print(f"\n-- Portfolio Summary (Equal Weight, 1/{n_pairs} per pair) --")
    print(f"  Total Pairs        : {n_pairs}")
    print(f"  Total Trades       : {total_trades}")
    print(f"  Portfolio Return   : {portfolio_return:+.2%}")
    print(f"  Portfolio MDD (est): {portfolio_mdd:.2%}")
    print(f"  Avg Sharpe         : {avg_sharpe:.2f}")
    print(f"  Avg Win Rate       : {avg_wr:.1%}")
    print(f"  Avg EV/Trade       : {avg_ev:.4%}")

    monthly_return = portfolio_return / oos_months if oos_months > 0 else 0
    annual_return = (1 + monthly_return) ** 12 - 1

    print(f"\n-- Projected Annual Metrics --")
    print(f"  Monthly Return (est): {monthly_return:+.2%}")
    print(f"  Annual Return (est) : {annual_return:+.2%}")
    print(f"  Trades/Month (total): {total_trades / oos_months:.0f}")

    return portfolio_return, avg_sharpe, portfolio_mdd, total_trades


def portfolio_analysis():
    parser = argparse.ArgumentParser(description="Portfolio Analysis")
    parser.add_argument("--no-funding", action="store_true",
                        help="Disable funding rate cost (show without funding)")
    parser.add_argument("--funding-rate", type=float, default=None,
                        help="Funding rate per 8h per leg (default: 0.0001)")
    parser.add_argument("--compare", action="store_true",
                        help="Show both with and without funding for comparison")
    parser.add_argument("--momentum", action="store_true",
                        help="Enable momentum filter")
    parser.add_argument("--momentum-window", type=int, default=None,
                        help="Momentum lookback window in bars (default: 168)")
    args = parser.parse_args()

    PAIRS = [
        ("UNI/USDT:USDT", "FIL/USDT:USDT"),
        ("HBAR/USDT:USDT", "ONDO/USDT:USDT"),
        ("SOL/USDT:USDT", "XLM/USDT:USDT"),
        ("TRUMP/USDT:USDT", "FIL/USDT:USDT"),
        ("DOGE/USDT:USDT", "WLD/USDT:USDT"),
        ("1000SHIB/USDT:USDT", "ARB/USDT:USDT"),
    ]

    n_pairs = len(PAIRS)
    client = BinanceFuturesClient(settings.exchange)
    since_ms = int((time.time() - settings.screener.lookback_days * 86400) * 1000)

    # 기본 설정 (필터 완화)
    base_cfg = dataclasses.replace(
        settings.backtest,
        use_hurst=False,
        confirm_drop=0.0,
        use_coint_check=False,
    )

    if args.funding_rate is not None:
        base_cfg = dataclasses.replace(base_cfg, funding_rate_8h=args.funding_rate)
    if args.momentum:
        base_cfg = dataclasses.replace(base_cfg, use_momentum_filter=True)
    if args.momentum_window is not None:
        base_cfg = dataclasses.replace(base_cfg, use_momentum_filter=True, momentum_window=args.momentum_window)

    if args.compare:
        # -- Without Funding --
        cfg_no_funding = dataclasses.replace(base_cfg, use_funding=False)
        results_no = backtest_pairs(PAIRS, cfg_no_funding, client, since_ms)
        ret_no, sharpe_no, mdd_no, trades_no = print_results(
            results_no, "WITHOUT FUNDING COST", n_pairs)

        # -- With Funding --
        cfg_funding = dataclasses.replace(base_cfg, use_funding=True)
        results_yes = backtest_pairs(PAIRS, cfg_funding, client, since_ms)
        ret_yes, sharpe_yes, mdd_yes, trades_yes = print_results(
            results_yes, f"WITH FUNDING COST ({base_cfg.funding_rate_8h:.4%}/8h/leg)", n_pairs)

        # -- Comparison --
        print(f"\n{'='*70}")
        print(f"  FUNDING IMPACT COMPARISON")
        print(f"{'='*70}")
        print(f"  {'Metric':<25s} {'No Funding':>12s} {'With Funding':>14s} {'Delta':>10s}")
        print(f"  {'-'*61}")
        print(f"  {'Portfolio Return':<25s} {ret_no:>+11.2%} {ret_yes:>+13.2%} {ret_yes - ret_no:>+9.2%}")
        print(f"  {'Avg Sharpe':<25s} {sharpe_no:>12.2f} {sharpe_yes:>14.2f} {sharpe_yes - sharpe_no:>+10.2f}")
        print(f"  {'Portfolio MDD':<25s} {mdd_no:>12.2%} {mdd_yes:>14.2%} {mdd_yes - mdd_no:>+10.2%}")
        print(f"  {'Total Trades':<25s} {trades_no:>12d} {trades_yes:>14d} {trades_yes - trades_no:>10d}")

        print(f"\n  Per-Pair Delta:")
        for name in results_no:
            r_no = results_no[name]["return"]
            r_yes = results_yes[name]["return"]
            delta = r_yes - r_no
            status = "PROFIT" if r_yes > 0 else "LOSS"
            print(f"    {name:15s} | {r_no:+8.2%} -> {r_yes:+8.2%} | delta: {delta:+7.2%} | {status}")

        print(f"{'='*70}")

    else:
        # Single run
        if args.no_funding:
            cfg = dataclasses.replace(base_cfg, use_funding=False)
            label = "PORTFOLIO (No Funding Cost)"
        else:
            cfg = dataclasses.replace(base_cfg, use_funding=True)
            label = f"PORTFOLIO (Funding: {cfg.funding_rate_8h:.4%}/8h/leg)"

        results = backtest_pairs(PAIRS, cfg, client, since_ms)
        print_results(results, label, n_pairs)

        # Coin overlap analysis
        print(f"\n-- Coin Overlap Analysis --")
        coin_count: dict[str, int] = {}
        for coin_a, coin_b in PAIRS:
            for coin in (coin_a.split("/")[0], coin_b.split("/")[0]):
                coin_count[coin] = coin_count.get(coin, 0) + 1
        overlaps = {k: v for k, v in coin_count.items() if v > 1}
        if overlaps:
            for coin, count in sorted(overlaps.items(), key=lambda x: -x[1]):
                print(f"  {coin}: appears in {count} pairs (correlation risk)")
        else:
            print("  No coin overlap detected (good diversification)")
        print("=" * 70)


if __name__ == "__main__":
    portfolio_analysis()
