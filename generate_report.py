"""
상위 N개 페어의 백테스트 결과를 인터랙티브 HTML 대시보드로 생성한다. (v2)
- Walk-Forward 지원: Train/Test 구간 구분 표시
- Grid Search 최적화 파라미터 표시
- v2: Kalman, Hurst, Adaptive Lookback, Vol Normalization 표시
- 페어 테이블 (클릭 가능, Hurst/HL_CoV/Vol_Ratio 컬럼 추가)
- 정규화 가격 차트 (두 코인 오버레이)
- 스프레드 + Z-score 차트 (Hurst 오버레이)
- 에퀴티 커브
- 개별 트레이드 상세

Usage: python generate_report.py [N]    (default N=10)
"""
import argparse
import dataclasses
import json
import sys
import time

import numpy as np
import pandas as pd

from config.settings import settings
from core.backtester import Backtester
from utils.exchange import BinanceFuturesClient
from utils.statistics import calc_hedge_ratio, calc_spread, calc_zscore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("n", nargs="?", type=int, default=10, help="Top N pairs")
    parser.add_argument("--no-hurst", action="store_true")
    parser.add_argument("--no-confirm", action="store_true")
    parser.add_argument("--no-coint", action="store_true")
    parser.add_argument("--no-funding", action="store_true")
    parser.add_argument("--funding-rate", type=float, default=None)
    parser.add_argument("--momentum", action="store_true")
    parser.add_argument("--momentum-window", type=int, default=None)
    args = parser.parse_args()

    n = args.n
    pairs = pd.read_csv("data/pairs_universe.csv").head(n)
    client = BinanceFuturesClient(settings.exchange)
    since_ms = int((time.time() - settings.screener.lookback_days * 86400) * 1000)

    # 1) OHLCV 캐시
    cache = {}
    symbols = set(pairs["Coin_A"].tolist() + pairs["Coin_B"].tolist())
    for i, sym in enumerate(symbols):
        print(f"Fetching [{i+1}/{len(symbols)}] {sym}")
        cache[sym] = client.fetch_ohlcv(sym, "1h", since_ms=since_ms)

    # 2) 각 페어별 데이터 + Walk-Forward 백테스트
    pair_data = []
    for rank, row in pairs.iterrows():
        a, b = row["Coin_A"], row["Coin_B"]
        df_a, df_b = cache[a], cache[b]
        idx = df_a.index.intersection(df_b.index)
        pa, pb = df_a.loc[idx, "close"], df_b.loc[idx, "close"]

        bt_cfg = settings.backtest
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
        if args.momentum:
            bt_cfg = dataclasses.replace(bt_cfg, use_momentum_filter=True)
        if args.momentum_window is not None:
            bt_cfg = dataclasses.replace(bt_cfg, use_momentum_filter=True, momentum_window=args.momentum_window)

        bt = Backtester(pa, pb, bt_cfg, walk_forward=True)
        report = bt.run_with_optimized_params()

        # 정규화 가격 (첫 값 = 1.0)
        norm_a = (pa / pa.iloc[0]).tolist()
        norm_b = (pb / pb.iloc[0]).tolist()
        timestamps = [t.isoformat() for t in idx]

        # 스프레드, Z-score, Hurst
        hedge = bt.hedge_ratio
        spread = bt.spread
        zscore = bt.zscore
        hurst_series = bt.hurst_series

        # 에퀴티 커브
        equity = [1.0]
        for t in report.trades:
            equity.append(equity[-1] * (1 + t.net_return))

        # 트레이드 정보
        trades_json = []
        for t in report.trades:
            trades_json.append({
                "entry_idx": t.entry_idx,
                "exit_idx": t.exit_idx,
                "direction": t.direction,
                "entry_z": t.entry_z,
                "exit_z": t.exit_z,
                "gross_return": round(t.gross_return * 100, 3),
                "net_return": round(t.net_return * 100, 3),
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "is_stop": getattr(t, 'is_stop', False),
            })

        # 샘플링 (전부 보내면 무거우므로 매 2봉)
        step = 2
        train_end_sampled = bt.train_end // step

        # 최적화된 파라미터 또는 기본값
        opt = report.optimized_params if report.optimized_params else {}

        # v2 screener 컬럼 (CSV에 있을 수도, 없을 수도)
        hurst_val = row.get("Hurst", None)
        hl_cov_val = row.get("HL_CoV", None)
        vol_ratio_val = row.get("Vol_Ratio", None)
        score_val = row.get("Score", None)

        pair_data.append({
            "rank": rank + 1,
            "coin_a": a.split("/")[0],
            "coin_b": b.split("/")[0],
            "symbol_a": a,
            "symbol_b": b,
            "pvalue": row["P_value"],
            "halflife": row["Half_life"],
            "correlation": row["Correlation"],
            "hedge_ratio": round(hedge, 6),
            "total_trades": report.total_trades,
            "win_rate": round(report.win_rate * 100, 1),
            "cum_return": round(report.cumulative_return * 100, 1),
            "mdd": round(report.max_drawdown * 100, 1),
            "ev_per_trade": round(report.ev_per_trade * 100, 3),
            "sharpe_ratio": report.sharpe_ratio,
            "timestamps": timestamps[::step],
            "norm_a": [round(v, 5) for v in norm_a[::step]],
            "norm_b": [round(v, 5) for v in norm_b[::step]],
            "spread": [round(v, 6) for v in spread.tolist()[::step]],
            "zscore": [round(v, 4) if not np.isnan(v) else None for v in zscore.tolist()[::step]],
            "hurst": [round(v, 4) if not np.isnan(v) else None for v in hurst_series.tolist()[::step]],
            "trades": trades_json,
            "equity": [round(v, 5) for v in equity],
            "train_end": train_end_sampled,
            "train_bars": report.train_size,
            "test_bars": report.test_size,
            "params": {
                "lookback": opt.get("lookback_window", settings.backtest.lookback_window),
                "entry_z": opt.get("entry_z", settings.backtest.entry_z),
                "exit_z": opt.get("exit_z", settings.backtest.exit_z),
                "stop_z": settings.backtest.stop_z,
                "confirm_drop": opt.get("confirm_drop", settings.backtest.confirm_drop),
                "maker_fee": settings.backtest.maker_fee * 100,
                "taker_fee": settings.backtest.taker_fee * 100,
                "slippage": settings.backtest.slippage * 100,
                "train_sharpe": opt.get("sharpe", 0.0),
                # v2 params
                "use_kalman": settings.backtest.use_kalman,
                "hurst_threshold": settings.backtest.hurst_threshold,
                "adaptive_lookback": settings.backtest.adaptive_lookback,
                "vol_normalize": settings.backtest.vol_normalize,
            },
            "rolling_stats": report.rolling_stats or {},
            # v2 screener data
            "hurst_screener": round(float(hurst_val), 4) if hurst_val is not None and not pd.isna(hurst_val) else None,
            "hl_cov": round(float(hl_cov_val), 4) if hl_cov_val is not None and not pd.isna(hl_cov_val) else None,
            "vol_ratio": round(float(vol_ratio_val), 2) if vol_ratio_val is not None and not pd.isna(vol_ratio_val) else None,
            "score": round(float(score_val), 6) if score_val is not None and not pd.isna(score_val) else None,
            # 풀 인덱스 → 샘플링 인덱스 변환 비율
            "sample_step": step,
        })
        print(f"  [{rank+1}/{n}] {a.split('/')[0]} / {b.split('/')[0]} done  "
              f"(trades={report.total_trades}, return={report.cumulative_return:.2%}, "
              f"sharpe={report.sharpe_ratio:.2f})")

    # 3) HTML 생성
    html = build_html(pair_data)
    out_path = "data/backtest_report.html"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nReport saved to {out_path}")


def build_html(pair_data: list) -> str:
    data_json = json.dumps(pair_data, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pairs Trading Backtest Report v2</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-annotation@3.1.0/dist/chartjs-plugin-annotation.min.js"></script>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; background: #0a0e17; color: #e0e0e0; }}

/* -- Header -- */
.header {{
  background: linear-gradient(135deg, #0f1923, #1a2332);
  padding: 24px 32px;
  border-bottom: 1px solid #1e2d3d;
}}
.header h1 {{ font-size: 22px; font-weight: 600; color: #fff; }}
.header p {{ font-size: 13px; color: #8899aa; margin-top: 4px; }}

/* -- Layout -- */
.container {{ display: flex; height: calc(100vh - 80px); }}
.sidebar {{
  width: 560px; min-width: 560px;
  background: #0d1117;
  border-right: 1px solid #1e2d3d;
  overflow-y: auto;
}}
.main {{
  flex: 1;
  overflow-y: auto;
  padding: 24px;
}}

/* -- Pair Table -- */
.pair-table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
.pair-table th {{
  position: sticky; top: 0; z-index: 10;
  background: #161b22; color: #8899aa; font-weight: 600;
  padding: 10px 6px; text-align: right; border-bottom: 1px solid #1e2d3d;
  font-size: 10px; text-transform: uppercase; letter-spacing: 0.5px;
}}
.pair-table th:first-child, .pair-table th:nth-child(2) {{ text-align: left; }}
.pair-table td {{ padding: 10px 6px; text-align: right; border-bottom: 1px solid #151b23; }}
.pair-table td:first-child {{ text-align: center; color: #586e75; }}
.pair-table td:nth-child(2) {{ text-align: left; font-weight: 600; color: #c9d1d9; }}
.pair-table tr {{ cursor: pointer; transition: background 0.15s; }}
.pair-table tr:hover {{ background: #161b22; }}
.pair-table tr.active {{ background: #1c2a3a; }}
.positive {{ color: #3fb950; }}
.negative {{ color: #f85149; }}

/* -- Chart Area -- */
.chart-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 20px;
}}
.chart-box {{
  background: #0d1117;
  border: 1px solid #1e2d3d;
  border-radius: 8px;
  padding: 16px;
}}
.chart-box.full {{ grid-column: 1 / -1; }}
.chart-box h3 {{
  font-size: 13px; font-weight: 600; color: #8899aa;
  margin-bottom: 12px; text-transform: uppercase; letter-spacing: 0.5px;
}}
.chart-box canvas {{ width: 100% !important; }}

/* -- Stats Cards -- */
.stats-row {{
  display: grid;
  grid-template-columns: repeat(8, 1fr);
  gap: 12px;
  margin-bottom: 20px;
}}
.stat-card {{
  background: #0d1117;
  border: 1px solid #1e2d3d;
  border-radius: 8px;
  padding: 14px;
  text-align: center;
}}
.stat-card .label {{ font-size: 11px; color: #586e75; text-transform: uppercase; letter-spacing: 0.5px; }}
.stat-card .value {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}

/* -- Params Info -- */
.params-bar {{
  display: flex; gap: 16px; flex-wrap: wrap;
  margin-bottom: 20px; padding: 12px 16px;
  background: #0d1117; border: 1px solid #1e2d3d; border-radius: 8px;
  font-size: 12px; color: #8899aa;
}}
.params-bar span {{ color: #c9d1d9; font-weight: 600; }}
.params-bar .optimized {{ color: #f59e0b; font-weight: 700; }}
.params-bar .v2tag {{ color: #8b5cf6; font-weight: 700; }}

/* -- WF Badge -- */
.wf-badge {{
  display: inline-block;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}}
.wf-badge.train {{ background: rgba(59,130,246,0.15); color: #3b82f6; }}
.wf-badge.test {{ background: rgba(245,158,11,0.15); color: #f59e0b; }}
.wf-badge.v2 {{ background: rgba(139,92,246,0.15); color: #8b5cf6; }}

/* -- Trade Table -- */
.trade-table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 12px; }}
.trade-table th {{
  background: #161b22; color: #8899aa; font-weight: 600;
  padding: 8px 6px; text-align: right; border-bottom: 1px solid #1e2d3d;
  font-size: 10px; text-transform: uppercase;
}}
.trade-table th:first-child, .trade-table th:nth-child(2) {{ text-align: left; }}
.trade-table td {{ padding: 7px 6px; text-align: right; border-bottom: 1px solid #151b23; font-family: 'Consolas', monospace; }}
.trade-table td:first-child {{ text-align: center; }}
.trade-table td:nth-child(2) {{ text-align: left; }}

/* -- Placeholder -- */
.placeholder {{
  display: flex; align-items: center; justify-content: center;
  height: 100%; color: #586e75; font-size: 15px;
}}

/* scrollbar */
::-webkit-scrollbar {{ width: 6px; }}
::-webkit-scrollbar-track {{ background: #0a0e17; }}
::-webkit-scrollbar-thumb {{ background: #2a3444; border-radius: 3px; }}
</style>
</head>
<body>

<div class="header">
  <h1>Crypto Pairs Trading &mdash; Adaptive v2 Report</h1>
  <p>Top cointegrated pairs &middot; 6-month 1H &middot; Kalman + Hurst + Adaptive LB + Vol Norm &middot; Rolling Walk-Forward</p>
</div>

<div class="container">
  <div class="sidebar">
    <table class="pair-table">
      <thead>
        <tr>
          <th>#</th><th>Pair</th><th>Trades</th><th>Win%</th><th>Return</th><th>MDD</th><th>Sharpe</th><th>EV/T</th><th>Hurst</th><th>HL_CoV</th><th>VRatio</th>
        </tr>
      </thead>
      <tbody id="pairTableBody"></tbody>
    </table>
  </div>
  <div class="main" id="mainArea">
    <div class="placeholder">Click a pair from the left table to view charts</div>
  </div>
</div>

<script>
const DATA = {data_json};

// -- Render sidebar table --
const tbody = document.getElementById('pairTableBody');
DATA.forEach((p, i) => {{
  const tr = document.createElement('tr');
  tr.dataset.idx = i;
  const retClass = p.cum_return >= 0 ? 'positive' : 'negative';
  const evClass = p.ev_per_trade >= 0 ? 'positive' : 'negative';
  const shrClass = p.sharpe_ratio >= 0 ? 'positive' : 'negative';
  const hurst = p.hurst_screener != null ? p.hurst_screener.toFixed(2) : '-';
  const hlcov = p.hl_cov != null ? p.hl_cov.toFixed(2) : '-';
  const vr = p.vol_ratio != null ? p.vol_ratio.toFixed(1) : '-';
  tr.innerHTML = `
    <td>${{p.rank}}</td>
    <td>${{p.coin_a}} / ${{p.coin_b}}</td>
    <td>${{p.total_trades}}</td>
    <td>${{p.win_rate}}%</td>
    <td class="${{retClass}}">${{p.cum_return > 0 ? '+' : ''}}${{p.cum_return}}%</td>
    <td class="negative">${{p.mdd}}%</td>
    <td class="${{shrClass}}">${{p.sharpe_ratio.toFixed(2)}}</td>
    <td class="${{evClass}}">${{p.ev_per_trade > 0 ? '+' : ''}}${{p.ev_per_trade}}%</td>
    <td>${{hurst}}</td>
    <td>${{hlcov}}</td>
    <td>${{vr}}</td>
  `;
  tr.addEventListener('click', () => selectPair(i));
  tbody.appendChild(tr);
}});

// -- Chart instances --
let charts = {{}};

function destroyCharts() {{
  Object.values(charts).forEach(c => c.destroy());
  charts = {{}};
}}

function selectPair(idx) {{
  // highlight row
  document.querySelectorAll('.pair-table tr').forEach(r => r.classList.remove('active'));
  tbody.children[idx].classList.add('active');

  const p = DATA[idx];
  const main = document.getElementById('mainArea');
  destroyCharts();

  // build layout
  const rs = p.rolling_stats || {{}};
  const params = p.params || {{}};
  main.innerHTML = `
    <div class="params-bar">
      <div><span class="wf-badge train">TRAIN</span> ${{p.train_bars}} bars</div>
      <div><span class="wf-badge test">ROLLING TEST</span> ${{p.test_bars}} bars</div>
      <div>|</div>
      <div>Lookback: <span class="optimized">${{params.lookback}}</span></div>
      <div>Entry Z: <span class="optimized">+/-${{params.entry_z}}</span></div>
      <div>Exit Z: <span class="optimized">${{params.exit_z}}</span></div>
      <div>Stop Z: <span>+/-${{params.stop_z}}</span></div>
      <div>Confirm Drop: <span class="optimized">${{params.confirm_drop}}</span></div>
      <div>|</div>
      <div>Kalman: <span class="v2tag">${{params.use_kalman ? 'ON' : 'OFF'}}</span></div>
      <div>Hurst: <span class="v2tag">&lt;${{params.hurst_threshold}}</span></div>
      <div>Adaptive LB: <span class="v2tag">${{params.adaptive_lookback ? 'ON' : 'OFF'}}</span></div>
      <div>Vol Norm: <span class="v2tag">${{params.vol_normalize ? 'ON' : 'OFF'}}</span></div>
      <div>|</div>
      <div>Armed: <span>${{rs.arm_count || 0}}</span></div>
      <div>Confirmed: <span style="color:#3fb950">${{rs.arm_confirmed || 0}}</span></div>
      <div>Timeout: <span style="color:${{(rs.arm_timeouts||0)>0?'#f59e0b':'#3fb950'}}">${{rs.arm_timeouts || 0}}</span></div>
      <div>|</div>
      <div>Refits: <span>${{rs.refit_count || 0}}</span></div>
      <div>Coint Fail: <span style="color:${{(rs.coint_failures||0)>0?'#f85149':'#3fb950'}}">${{rs.coint_failures || 0}}</span></div>
      <div>SL Trades: <span style="color:${{(rs.stop_trades||0)>0?'#f85149':'#3fb950'}}">${{rs.stop_trades || 0}}</span></div>
      <div>Cooldowns: <span>${{rs.cooldown_skips || 0}} bars</span></div>
      <div>Hurst Blocks: <span style="color:#8b5cf6">${{rs.hurst_blocks || 0}}</span></div>
      <div>Final LB: <span>${{rs.final_lookback || 'N/A'}}</span></div>
      <div>|</div>
      <div>Hedge: <span>${{p.hedge_ratio}}</span></div>
      <div>HL: <span>${{p.halflife}}h</span></div>
      <div>Train Sharpe: <span class="optimized">${{params.train_sharpe ? params.train_sharpe.toFixed(2) : '0.00'}}</span></div>
    </div>
    <div class="stats-row">
      <div class="stat-card"><div class="label">Total Trades</div><div class="value">${{p.total_trades}}</div></div>
      <div class="stat-card"><div class="label">Win Rate</div><div class="value">${{p.win_rate}}%</div></div>
      <div class="stat-card"><div class="label">Cum. Return</div><div class="value ${{p.cum_return >= 0 ? 'positive' : 'negative'}}">${{p.cum_return > 0 ? '+' : ''}}${{p.cum_return}}%</div></div>
      <div class="stat-card"><div class="label">Max Drawdown</div><div class="value negative">${{p.mdd}}%</div></div>
      <div class="stat-card"><div class="label">Sharpe (OOS)</div><div class="value ${{p.sharpe_ratio >= 0 ? 'positive' : 'negative'}}">${{p.sharpe_ratio.toFixed(2)}}</div></div>
      <div class="stat-card"><div class="label">EV / Trade</div><div class="value ${{p.ev_per_trade >= 0 ? 'positive' : 'negative'}}">${{p.ev_per_trade > 0 ? '+' : ''}}${{p.ev_per_trade}}%</div></div>
      <div class="stat-card"><div class="label">Hurst Blocks</div><div class="value" style="color:#8b5cf6">${{rs.hurst_blocks || 0}}</div></div>
      <div class="stat-card"><div class="label">Correlation</div><div class="value">${{p.correlation}}</div></div>
    </div>
    <div class="chart-grid">
      <div class="chart-box full"><h3>Normalized Price (base=1.0)</h3><canvas id="chartPrice" height="90"></canvas></div>
      <div class="chart-box full"><h3>Z-Score &amp; Hurst <span class="wf-badge v2" style="margin-left:8px">v2</span> <span class="wf-badge test" style="margin-left:4px">TEST ONLY</span></h3><canvas id="chartZscore" height="110"></canvas></div>
      <div class="chart-box"><h3>Spread (Vol-Normalized)</h3><canvas id="chartSpread" height="80"></canvas></div>
      <div class="chart-box"><h3>Equity Curve <span class="wf-badge test" style="margin-left:8px">OOS</span></h3><canvas id="chartEquity" height="80"></canvas></div>
      <div class="chart-box full"><h3>Trade Log (Out-of-Sample)</h3>
        <table class="trade-table">
          <thead><tr><th>#</th><th>Direction</th><th>Entry Time</th><th>Exit Time</th><th>Entry Z</th><th>Exit Z</th><th>Gross%</th><th>Net%</th><th>Exit</th></tr></thead>
          <tbody id="tradeLog"></tbody>
        </table>
      </div>
    </div>
  `;

  renderCharts(p);
  renderTradeLog(p);
}}

function renderCharts(p) {{
  const labels = p.timestamps.map(t => t.slice(0, 10));
  const step = p.sample_step;
  const trainEnd = p.train_end;

  // -- Train/Test split annotation --
  const splitAnnotation = {{
    trainZone: {{
      type: 'box',
      xMin: 0,
      xMax: trainEnd,
      backgroundColor: 'rgba(59,130,246,0.04)',
      borderColor: 'rgba(59,130,246,0.2)',
      borderWidth: 0,
    }},
    splitLine: {{
      type: 'line',
      xMin: trainEnd,
      xMax: trainEnd,
      borderColor: '#f59e0b',
      borderWidth: 2,
      borderDash: [8, 4],
      label: {{
        display: true,
        content: 'Train | Test',
        position: 'start',
        color: '#f59e0b',
        font: {{ size: 11, weight: 'bold' }},
        backgroundColor: 'rgba(10,14,23,0.8)',
        padding: 4,
      }},
    }},
  }};

  // -- trade zones for annotations --
  const tradeAnnotations = {{}};
  p.trades.forEach((t, i) => {{
    const entryLabel = Math.floor(t.entry_idx / step);
    const exitLabel = Math.floor(t.exit_idx / step);
    const isWin = t.net_return > 0;
    tradeAnnotations[`trade_${{i}}`] = {{
      type: 'box',
      xMin: entryLabel,
      xMax: exitLabel,
      backgroundColor: isWin ? 'rgba(63,185,80,0.08)' : 'rgba(248,81,73,0.08)',
      borderColor: isWin ? 'rgba(63,185,80,0.3)' : 'rgba(248,81,73,0.3)',
      borderWidth: 1,
    }};
  }});

  // -- 1. Price Chart --
  const priceAnnotations = {{ ...splitAnnotation }};
  p.trades.forEach((t, i) => {{
    const ei = Math.floor(t.entry_idx / step);
    const xi = Math.floor(t.exit_idx / step);
    const isWin = t.net_return > 0;
    priceAnnotations[`pt_${{i}}`] = {{
      type: 'box', xMin: ei, xMax: xi,
      backgroundColor: isWin ? 'rgba(63,185,80,0.07)' : 'rgba(248,81,73,0.07)',
      borderWidth: 0,
    }};
    priceAnnotations[`pe_${{i}}`] = {{
      type: 'line', xMin: ei, xMax: ei,
      borderColor: '#3b82f6', borderWidth: 1, borderDash: [3,3],
    }};
    priceAnnotations[`px_${{i}}`] = {{
      type: 'line', xMin: xi, xMax: xi,
      borderColor: isWin ? '#3fb950' : '#f85149', borderWidth: 1, borderDash: [3,3],
    }};
  }});

  charts.price = new Chart(document.getElementById('chartPrice'), {{
    type: 'line',
    data: {{
      labels,
      datasets: [
        {{ label: p.coin_a, data: p.norm_a, borderColor: '#3b82f6', borderWidth: 1.5, pointRadius: 0, tension: 0.1 }},
        {{ label: p.coin_b, data: p.norm_b, borderColor: '#f59e0b', borderWidth: 1.5, pointRadius: 0, tension: 0.1 }},
      ]
    }},
    options: {{
      responsive: true,
      interaction: {{ mode: 'index', intersect: false }},
      scales: {{
        x: {{ ticks: {{ maxTicksLimit: 15, color: '#586e75', font: {{ size: 10 }} }}, grid: {{ color: '#151b23' }} }},
        y: {{ ticks: {{ color: '#586e75', font: {{ size: 10 }} }}, grid: {{ color: '#151b23' }} }},
      }},
      plugins: {{
        legend: {{ labels: {{ color: '#8899aa', font: {{ size: 11 }} }} }},
        annotation: {{ annotations: priceAnnotations }},
      }},
    }}
  }});

  // -- 2. Z-Score + Hurst Chart (dual Y-axis) --
  const zAnnotations = {{
    ...splitAnnotation,
    entryHigh: {{ type: 'line', yMin: p.params.entry_z, yMax: p.params.entry_z, borderColor: '#f59e0b', borderWidth: 1, borderDash: [6,3], label: {{ display: true, content: 'Entry +' + p.params.entry_z, position: 'start', color: '#f59e0b', font: {{ size: 10 }}, backgroundColor: 'transparent' }} }},
    entryLow:  {{ type: 'line', yMin: -p.params.entry_z, yMax: -p.params.entry_z, borderColor: '#f59e0b', borderWidth: 1, borderDash: [6,3], label: {{ display: true, content: 'Entry -' + p.params.entry_z, position: 'start', color: '#f59e0b', font: {{ size: 10 }}, backgroundColor: 'transparent' }} }},
    exitHigh:  {{ type: 'line', yMin: p.params.exit_z, yMax: p.params.exit_z, borderColor: '#3fb950', borderWidth: 1, borderDash: [4,4], label: {{ display: true, content: 'Exit +' + p.params.exit_z, position: 'start', color: '#3fb950', font: {{ size: 10 }}, backgroundColor: 'transparent' }} }},
    exitLow:   {{ type: 'line', yMin: -p.params.exit_z, yMax: -p.params.exit_z, borderColor: '#3fb950', borderWidth: 1, borderDash: [4,4], label: {{ display: true, content: 'Exit -' + p.params.exit_z, position: 'start', color: '#3fb950', font: {{ size: 10 }}, backgroundColor: 'transparent' }} }},
    stopHigh:  {{ type: 'line', yMin: p.params.stop_z, yMax: p.params.stop_z, borderColor: '#f85149', borderWidth: 1, borderDash: [4,4], label: {{ display: true, content: 'Stop +' + p.params.stop_z, position: 'start', color: '#f85149', font: {{ size: 10 }}, backgroundColor: 'transparent' }} }},
    stopLow:   {{ type: 'line', yMin: -p.params.stop_z, yMax: -p.params.stop_z, borderColor: '#f85149', borderWidth: 1, borderDash: [4,4], label: {{ display: true, content: 'Stop -' + p.params.stop_z, position: 'start', color: '#f85149', font: {{ size: 10 }}, backgroundColor: 'transparent' }} }},
    ...tradeAnnotations,
  }};

  // entry/exit point datasets
  const zEntryData = new Array(labels.length).fill(null);
  const zExitData = new Array(labels.length).fill(null);
  p.trades.forEach(t => {{
    const ei = Math.floor(t.entry_idx / step);
    const xi = Math.floor(t.exit_idx / step);
    if (ei < p.zscore.length) zEntryData[ei] = p.zscore[ei];
    if (xi < p.zscore.length) zExitData[xi] = p.zscore[xi];
  }});

  // Hurst data for right Y axis
  const hurstData = p.hurst || [];

  charts.zscore = new Chart(document.getElementById('chartZscore'), {{
    type: 'line',
    data: {{
      labels,
      datasets: [
        {{ label: 'Z-Score', data: p.zscore, borderColor: '#8b5cf6', borderWidth: 1.5, pointRadius: 0, tension: 0.1, fill: false, yAxisID: 'y' }},
        {{ label: 'Entry', data: zEntryData, borderColor: '#3b82f6', backgroundColor: '#3b82f6', pointRadius: 6, pointStyle: 'triangle', showLine: false, yAxisID: 'y' }},
        {{ label: 'Exit', data: zExitData, borderColor: '#ef4444', backgroundColor: '#ef4444', pointRadius: 6, pointStyle: 'rectRot', showLine: false, yAxisID: 'y' }},
        {{ label: 'Hurst', data: hurstData, borderColor: 'rgba(236,72,153,0.7)', borderWidth: 1.5, pointRadius: 0, tension: 0.1, fill: false, yAxisID: 'y1', borderDash: [4,2] }},
      ]
    }},
    options: {{
      responsive: true,
      interaction: {{ mode: 'index', intersect: false }},
      scales: {{
        x: {{ ticks: {{ maxTicksLimit: 15, color: '#586e75', font: {{ size: 10 }} }}, grid: {{ color: '#151b23' }} }},
        y: {{ position: 'left', ticks: {{ color: '#586e75', font: {{ size: 10 }} }}, grid: {{ color: '#151b23' }} }},
        y1: {{
          position: 'right',
          min: 0, max: 1,
          ticks: {{ color: 'rgba(236,72,153,0.7)', font: {{ size: 10 }} }},
          grid: {{ drawOnChartArea: false }},
          title: {{ display: true, text: 'Hurst', color: 'rgba(236,72,153,0.7)', font: {{ size: 11 }} }},
        }},
      }},
      plugins: {{
        legend: {{ labels: {{ color: '#8899aa', font: {{ size: 11 }} }} }},
        annotation: {{
          annotations: {{
            ...zAnnotations,
            hurstLine: {{
              type: 'line', yMin: 0.5, yMax: 0.5, yScaleID: 'y1',
              borderColor: 'rgba(236,72,153,0.5)', borderWidth: 1, borderDash: [8,4],
              label: {{ display: true, content: 'H=0.5', position: 'end', color: 'rgba(236,72,153,0.7)', font: {{ size: 10 }}, backgroundColor: 'transparent' }},
            }},
          }},
        }},
      }},
    }}
  }});

  // -- 3. Spread Chart --
  charts.spread = new Chart(document.getElementById('chartSpread'), {{
    type: 'line',
    data: {{
      labels,
      datasets: [
        {{ label: 'Spread', data: p.spread, borderColor: '#06b6d4', borderWidth: 1.2, pointRadius: 0, tension: 0.1, fill: false }},
      ]
    }},
    options: {{
      responsive: true,
      scales: {{
        x: {{ ticks: {{ maxTicksLimit: 10, color: '#586e75', font: {{ size: 10 }} }}, grid: {{ color: '#151b23' }} }},
        y: {{ ticks: {{ color: '#586e75', font: {{ size: 10 }} }}, grid: {{ color: '#151b23' }} }},
      }},
      plugins: {{
        legend: {{ display: false }},
        annotation: {{ annotations: {{ ...splitAnnotation, ...tradeAnnotations }} }},
      }},
    }}
  }});

  // -- 4. Equity Curve --
  const eqLabels = p.equity.map((_, i) => i === 0 ? 'Start' : `T${{i}}`);
  charts.equity = new Chart(document.getElementById('chartEquity'), {{
    type: 'line',
    data: {{
      labels: eqLabels,
      datasets: [
        {{ label: 'Equity', data: p.equity, borderColor: '#3fb950', borderWidth: 2, pointRadius: 3, pointBackgroundColor: p.equity.map((v, i) => i === 0 ? '#3fb950' : (v >= p.equity[i-1] ? '#3fb950' : '#f85149')), tension: 0.2,
           fill: {{ target: 'origin', above: 'rgba(63,185,80,0.08)', below: 'rgba(248,81,73,0.08)' }} }},
      ]
    }},
    options: {{
      responsive: true,
      scales: {{
        x: {{ ticks: {{ color: '#586e75', font: {{ size: 10 }} }}, grid: {{ color: '#151b23' }} }},
        y: {{ ticks: {{ color: '#586e75', font: {{ size: 10 }}, callback: v => (v*100-100).toFixed(0)+'%' }}, grid: {{ color: '#151b23' }} }},
      }},
      plugins: {{ legend: {{ display: false }} }},
    }}
  }});
}}

function renderTradeLog(p) {{
  const log = document.getElementById('tradeLog');
  p.trades.forEach((t, i) => {{
    const tr = document.createElement('tr');
    const netClass = t.net_return >= 0 ? 'positive' : 'negative';
    const dir = t.direction === 'short_spread'
      ? '<span style="color:#f59e0b">Short Spread</span>'
      : '<span style="color:#3b82f6">Long Spread</span>';
    const exitTag = t.is_stop ? '<span style="color:#f85149;font-weight:700">STOP</span>' : '<span style="color:#3fb950">TP</span>';
    tr.innerHTML = `
      <td>${{i+1}}</td>
      <td>${{dir}}</td>
      <td style="font-size:11px">${{t.entry_time.slice(0,16)}}</td>
      <td style="font-size:11px">${{t.exit_time.slice(0,16)}}</td>
      <td>${{t.entry_z.toFixed(2)}}</td>
      <td>${{t.exit_z.toFixed(2)}}</td>
      <td>${{t.gross_return.toFixed(2)}}%</td>
      <td class="${{netClass}}">${{t.net_return >= 0 ? '+' : ''}}${{t.net_return.toFixed(2)}}%</td>
      <td>${{exitTag}}</td>
    `;
    log.appendChild(tr);
  }});
}}

// auto-select first pair
selectPair(0);
</script>
</body>
</html>"""


if __name__ == "__main__":
    main()
