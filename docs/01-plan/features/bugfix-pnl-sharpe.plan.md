# Plan: P&L 계산 및 Sharpe Ratio 버그 수정

> Feature: bugfix-pnl-sharpe
> Created: 2026-02-21
> Status: In Progress
> Phase: Plan

---

## 1. 목적

백테스트 결과의 신뢰성을 확보하기 위해 P&L 계산 오류와 Sharpe Ratio 연율화 오류를 수정한다.

## 2. 버그 목록

### BUG-1: P&L 계산에 hedge ratio 미반영 (Critical)

**파일**: `core/backtester.py` → `_calc_gross_return()`

**현재 코드**:
```python
r_a = (pa_exit - pa_entry) / pa_entry
r_b = (pb_exit - pb_entry) / pb_entry
if direction == "short_spread":
    return (-r_a + r_b) / 2      # hedge ratio 무시, 1:1 가정
else:
    return (r_a - r_b) / 2
```

**문제**: spread = A - β*B 로 시그널을 생성하면서, P&L은 β를 무시하고 1:1 비율로 계산.

**수정 방향**: Beta-neutral 배분 반영
- short_spread: $W on short A, $W*|β| on long B → 총 노출 = W*(1+|β|)
- return = (-r_a + |β|*r_b) / (1 + |β|)

### BUG-2: Sharpe Ratio 연율화 오류 (High)

**파일**: `core/backtester.py` → `_build_report()`

**현재 코드**:
```python
sharpe = float(ret_arr.mean() / ret_arr.std()) * np.sqrt(len(ret_arr))
```

**문제**: `sqrt(거래 수)`를 곱하는 것은 통계적으로 무의미. 연율화해야 함.

**수정 방향**:
```
avg_trade_hours = total_hours / N_trades
trades_per_year = 8760 / avg_trade_hours
sharpe = (mean / std) * sqrt(trades_per_year)
```

### BUG-3: Live Trader와 Backtester 일관성 (Medium)

**파일**: `core/live_trader.py` → `_enter()`

live_trader는 equal dollar(1:1)로 주문하는데, 수정된 backtester는 beta-neutral이 됨.
→ live_trader도 beta-neutral 배분으로 맞춰야 함.

## 3. 수정 범위

| 파일 | 변경 내용 |
|------|----------|
| `core/backtester.py` | `_calc_gross_return()` hedge ratio 반영 |
| `core/backtester.py` | `_build_report()` Sharpe 연율화 |
| `core/live_trader.py` | `_enter()` beta-neutral 주문 배분 |

## 4. 검증 방법

수정 전후 동일 페어(예: ETH/SOL)에 대해 백테스트 실행 → 결과 비교
