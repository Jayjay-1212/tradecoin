# Crypto Pairs Trading - 전략 진단 및 대안 제시

> **Summary**: 지금까지의 작업을 정리하고, 전략의 근본적 문제를 진단하며, 실현 가능한 대안을 제시한다
>
> **Project**: Crypto Pairs Trading System v2
> **Date**: 2026-02-25
> **Status**: Complete
> **Phase**: Plan (Strategic Diagnostic)
> **Previous Plans**: bugfix-pnl-sharpe, pairs-trading-improvement, profitability-assessment

---

## 1. 지금까지 한 일 (작업 요약)

### 1.1 시스템 구축 (v2 완성)

전체 시스템 아키텍처:

```
[Screener] → [Backtester] → [Portfolio Analysis] → [Live Trader]
   │              │                 │                    │
   ├ Top-50 코인  ├ Walk-Forward   ├ Equal-Weight       ├ Beta-Neutral
   ├ Engle-Granger├ Grid Search    ├ 6 Pairs            ├ WebSocket
   ├ v2 필터들    ├ Kalman Filter  └ Coin Overlap       └ Async Orders
   └ 85 pairs     ├ Hurst Gating
                   ├ Confirmation Entry
                   └ Adaptive Lookback
```

| 모듈 | 파일 | 상태 |
|------|------|------|
| CLI Entry | `main.py` | 완료 (7개 --no-* 플래그) |
| Screener | `core/pair_screener.py` | 완료 (v2 필터 + 통계 로깅) |
| Backtester | `core/backtester.py` | 완료 (버그 3건 수정) |
| Live Trader | `core/live_trader.py` | 완료 (beta-neutral PnL) |
| Statistics | `utils/statistics.py` | 완료 (Kalman, Hurst, etc.) |
| Portfolio | `portfolio_analysis.py` | 완료 (6-pair 시뮬레이션) |
| Report | `generate_report.py` | 완료 (HTML 리포트) |
| Config | `config/settings.py` | 완료 (frozen dataclass) |
| DB | `models/database.py` | 완료 (SQLite watchlist) |

### 1.2 버그 수정 (3건)

| # | 버그 | 수정 전 | 수정 후 | 영향 |
|---|------|---------|---------|------|
| BUG-1 | P&L에 hedge ratio 미반영 | `(-r_a + r_b) / 2` | `(-r_a + \|B\|*r_b) / (1+\|B\|)` | 수익률 왜곡 해소 |
| BUG-2 | Sharpe 연율화 오류 | `sqrt(N_trades)` | `sqrt(trades_per_year)` | Sharpe 정확도 |
| BUG-3 | Live trader 1:1 배분 | Equal dollar | Beta-neutral allocation | 실거래 일관성 |

### 1.3 필터 완화 실험

| 필터 | 원래 값 | 변경 값 | 이유 |
|------|---------|---------|------|
| Hurst Gating | threshold=0.50 | `use_hurst=False` | 크립토 Hurst 항상 > 0.85, 100% 차단 |
| Hurst Screener | max_hurst=0.45 | 1.01 (비활성화) | 1225 pairs 중 0개 통과 |
| Coint Check | 강제 적용 | `use_coint_check=False` | 쌍별 trade-off 존재 |
| Confirmation | confirm_drop=0.5 | 0.0 (즉시 진입) | 기회 손실 방지 |
| top_n_coins | 20 (190조합) | 50 (1225조합) | 유니버스 확대 |
| max_halflife_cov | 0.40 | 0.60 | 과도한 필터링 방지 |
| max_volatility_ratio | 2.5 | 3.0 | 과도한 필터링 방지 |

### 1.4 백테스트 결과 (OOS, 필터 완화 후)

**수익 페어 (4/10):**

| Pair | Return | Sharpe | MDD | Trades | 특징 |
|------|--------|--------|-----|--------|------|
| UNI/FIL | +112.75% | 1.95 | -12.84% | 35 | 압도적 수익, 전체의 ~50% |
| HBAR/ONDO | +27.55% | 2.65 | -6.51% | 31 | 가장 안정적 |
| DOGE/WLD | +14.71% | 3.39 | -2.84% | 9 | 최고 Sharpe, 적은 거래 |
| 1000SHIB/ARB | +10.21% | 1.00 | -11.49% | 14 | 보통 |

**손실 페어 (6/10):**

| Pair | Return | Sharpe | MDD |
|------|--------|--------|-----|
| TON/1000BONK | -60.65% | -4.68 | -64.31% |
| QNT/KAS | -30.05% | -0.36 | -54.17% |
| WLFI/RENDER | -33.24% | -1.06 | - |
| XRP/SOL | -23.23% | -1.29 | -43.21% |
| FIL/VET | -20.84% | -1.32 | - |
| ATOM/POL | -16.35% | -0.72 | - |

**포트폴리오 (6 pairs, equal weight):**

| 지표 | 값 |
|------|-----|
| 4개월 OOS 수익률 | +35.85% |
| Est. MDD | -9.18% |
| Avg Sharpe | 2.10 |
| 총 거래 수 | 125건 (31/월) |
| 평균 승률 | 54.4% |

---

## 2. 문제 진단 (무엇이 문제인가)

### 2.1 근본적 모순: 추세 시장에서 평균회귀 전략

```
전략의 전제:  "스프레드가 평균으로 돌아온다"
시장의 현실:  "크립토는 추세를 따른다" (Hurst > 0.85)

                 전략이 기대하는 것        실제 일어나는 것
                 ┌─────────────┐          ┌─────────────┐
 Z-score         │   /\   /\   │          │        /    │
                 │  /  \ /  \  │          │       /     │
                 │ /    X    \ │          │      /      │
 ─────────────── │/   /   \   \│ ──────── │─────/───────│
                 │             │          │    /        │
                 │             │          │   /         │
                 └─────────────┘          └─────────────┘
                  Mean-Reverting            Trending
```

이것이 가장 근본적인 문제다. Hurst exponent를 측정해보면 크립토 스프레드의 R/S Hurst는 **항상 0.85 이상**, 종종 1.0에 도달한다. 즉 스프레드 자체가 추세를 보인다.

**결과**: 전략의 핵심 가정이 시장 현실과 맞지 않는다.

### 2.2 스크리너의 낮은 예측력

| 관찰 | 수치 |
|------|------|
| 스크리너 Score 상위 10쌍 중 수익 | **4쌍 (40%)** |
| Score 상위 != 수익 상위 | Score 1위(TON/1000BONK)가 최악(-60%) |
| 손실 페어의 평균 MDD | **-54%** |
| 수익 페어의 평균 MDD | **-8%** |

스크리너의 Composite Score = `(1 - hurst) * (1/hl_cov) * (1/hl)` 는 OOS 수익과 거의 무관하다.

이유:
- Hurst 항상 비슷 (0.85~1.0) -> 변별력 없음
- 공적분 p-value가 낮아도 미래에 유지된다는 보장 없음
- 반감기가 짧아도 레짐 변화 시 발산 가능

### 2.3 펀딩레이트가 수익을 상쇄

```
포트폴리오 총 수익:     +35.85%  (4개월 OOS)
펀딩레이트 추정 비용:   -37.50%  (125건 x 양방향 x 5일 평균)
                        ────────
순 수익 추정:           ~ -1.65%  (적자)
```

계산 근거:
- Binance 기본 펀딩: 0.01% / 8h = 0.03% / 일
- 평균 보유기간: ~5일 (120시간 / 24)
- 양방향 포지션: 0.03% x 5일 x 2 legs = 0.30% / trade
- 125 trades x 0.30% = 37.5%

**UNI/FIL (+113%)만이 펀딩비용을 확실히 상쇄**하고, 나머지 페어들은 펀딩 반영 시 대부분 적자 전환 가능.

### 2.4 과적합 가능성

| 과적합 의심 요소 | 설명 |
|-----------------|------|
| 단일 시장 국면 | 6개월 데이터 = 2025.08~2026.02 한 국면만 |
| Grid Search | train에서 최적 파라미터 -> OOS에서도 bias 잔존 |
| Cherry-picking | 85쌍 중 상위 10쌍만 보고 6쌍 선택 |
| UNI/FIL 집중 | 포트폴리오 수익의 ~50%가 단일 페어 |
| Walk-Forward 한계 | 2개월 train / 2주 refit -> 충분한 OOS인가? |

### 2.5 실거래 추가 리스크

| 리스크 | 백테스트 가정 | 실거래 현실 |
|--------|-------------|------------|
| 슬리피지 | 고정 0.05% | 변동적, 급변시 1~5% |
| 주문 체결 | 즉시 체결 | 부분 체결, 지연 |
| 유동성 | 무제한 | 소형코인 유동성 부족 |
| 공적분 붕괴 | 과거 데이터 기준 | 미래에 갑자기 붕괴 |
| 거래소 장애 | 없음 | 변동성 피크 시 API 지연/다운 |

---

## 3. 종합 진단

### 3.1 전략 자체의 평가

| 평가 항목 | 점수 (10점) | 근거 |
|-----------|:-----------:|------|
| 통계적 엣지 | **6/10** | OOS에서 양의 수익, 하지만 40% 손실 페어 |
| 비용 반영 수익 | **3/10** | 펀딩레이트 반영 시 거의 0 또는 적자 |
| 안정성/일관성 | **4/10** | UNI/FIL 집중, 나머지 불안정 |
| 페어 선별 능력 | **3/10** | 스크리너 Score와 OOS 수익 무관 |
| 시장 적합성 | **4/10** | 추세 시장에 평균회귀 전략 = 구조적 모순 |
| 실거래 준비도 | **2/10** | 펀딩/슬리피지/유동성 미반영 |
| **종합** | **3.7/10** | **현재 상태로는 실거래 불가** |

### 3.2 핵심 결론 3줄 요약

1. **코드와 엔진은 잘 만들어졌다** - 버그 수정, Walk-Forward, Kalman Filter 등 기술적 완성도 높음
2. **전략의 전제가 크립토 시장과 맞지 않는다** - 추세 시장에서 평균회귀는 구조적 불리
3. **비용(펀딩레이트)을 반영하면 수익이 사라진다** - 인프라를 살리되 전략을 바꿔야 한다

---

## 4. 대안 제시

### 4.0 의사결정 프레임워크

```
현재 상황에서 선택지:

  A. 현 전략 개선 (Pairs Trading 유지)
     ├── A1. 펀딩레이트 모델 추가 후 재평가
     ├── A2. 모멘텀 필터 결합 (추세역행 방지)
     └── A3. 스프레드 비율 기반으로 전환 (공적분 제거)

  B. 전략 피벗 (인프라 재사용)
     ├── B1. Funding Rate Arbitrage (Cash & Carry)
     ├── B2. Cross-Exchange Spread Trading
     └── B3. Momentum + Mean Reversion Hybrid

  C. 전면 재설계
     ├── C1. ML 기반 Spread Prediction
     └── C2. 섹터 기반 Relative Value
```

### 4.1 [A1] 현 전략 + 펀딩레이트 모델

**개념**: 백테스터에 펀딩레이트 비용을 반영하여 "진짜 수익"을 확인

| 항목 | 상세 |
|------|------|
| 구현 난이도 | 중 (1-2일) |
| 코드 재사용 | 95% |
| 기대 효과 | 수익 페어 vs 손실 페어를 정확히 구분 |
| 리스크 | 수익이 거의 0이 될 가능성 |

```python
# 구현 아이디어
def _calc_funding_cost(self, entry_idx, exit_idx):
    hours_held = exit_idx - entry_idx  # 1h봉
    funding_periods = hours_held / 8   # 8시간마다 펀딩
    cost_per_period = 0.0001 * 2       # 양방향, 0.01% 기본
    return funding_periods * cost_per_period
```

**판정**: 반드시 해야 하는 최소한의 검증. 하지만 이것만으로는 전략이 살아나기 어려움.

### 4.2 [A2] Momentum-Enhanced Pairs Trading

**개념**: 기존 평균회귀 시그널 + 중기 모멘텀 필터

```
진입 조건 (현재):
  Z-score > entry_z → short spread

진입 조건 (개선):
  Z-score > entry_z
  AND coin_A의 7일 모멘텀 > coin_B의 7일 모멘텀  (A가 과매수)
  → short spread (모멘텀 반전 기대 + 평균회귀 시그널 일치)
```

| 항목 | 상세 |
|------|------|
| 구현 난이도 | 중 (2-3일) |
| 코드 재사용 | 85% |
| 기대 효과 | 추세 역행 거래 방지, 손실 페어 40% -> 20% 감소 |
| 리스크 | 거래 수 감소, 과적합 파라미터 추가 |

**판정**: 가성비 높은 개선. 추세 시장의 구조적 모순을 부분적으로 해결.

### 4.3 [B1] Funding Rate Arbitrage (가장 추천)

**개념**: 선물 펀딩레이트가 양수일 때 현물 매수 + 선물 매도 (Cash & Carry)

```
수익 구조:
  펀딩레이트 > 0 (대부분의 시간)
  → 현물 매수 (가격 변동 상관없이 보유)
  → 선물 매도 (펀딩레이트 수취)
  → 가격 변동은 현물/선물이 상쇄
  → 순수 펀딩레이트만 수익

예상 수익: 연 10-30% (레버리지 없이)
리스크: 매우 낮음 (펀딩 역전 시에만 손실)
```

| 항목 | 상세 |
|------|------|
| 구현 난이도 | 중 (3-5일) |
| 코드 재사용 | 60% (Exchange client, DB, CLI 재사용) |
| 기대 수익 | 연 10-30% (안정적) |
| 리스크 | 낮음 (시장 중립) |
| MDD 예상 | < 5% |

**재사용 가능한 컴포넌트:**
- `utils/exchange.py` - Binance API client
- `models/database.py` - SQLite watchlist/trades
- `main.py` - CLI 구조
- `config/settings.py` - Config 패턴

**새로 필요한 컴포넌트:**
- 펀딩레이트 실시간 모니터링
- 현물/선물 동시 주문 로직
- 펀딩레이트 역전 감지 + 청산

**판정**: 리스크 대비 수익이 가장 안정적. 현 인프라 60% 재사용. "확실히 돈을 벌 수 있는" 전략.

### 4.4 [B2] Cross-Exchange Spread Trading

**개념**: 같은 코인의 거래소 간 선물 가격 차이 활용

| 항목 | 상세 |
|------|------|
| 구현 난이도 | 높음 (1-2주) |
| 코드 재사용 | 40% |
| 기대 수익 | 연 5-15% |
| 리스크 | 낮음 (같은 자산) |

**판정**: 안정적이나 수익이 낮고, 두 거래소 인프라 필요.

### 4.5 [B3] Momentum + Mean Reversion Hybrid

**개념**: 장기 추세 방향 + 단기 평균회귀를 결합

```
장기 필터 (1일~1주):
  BTC 모멘텀 > 0 → "강세 레짐"
  BTC 모멘텀 < 0 → "약세 레짐"

단기 시그널 (1시간~4시간):
  강세 레짐 + 스프레드 하락 → Long spread (눌림목 매수)
  약세 레짐 + 스프레드 상승 → Short spread (반등 매도)
```

| 항목 | 상세 |
|------|------|
| 구현 난이도 | 중-높 (1주) |
| 코드 재사용 | 75% (Backtester 확장) |
| 기대 수익 | 연 20-60% (높은 변동성) |
| 리스크 | 중-높 (레짐 전환 시 손실) |

**판정**: 가장 높은 기대 수익이나 과적합 리스크도 높음. 연구 가치 있음.

---

## 5. 대안 비교표

| 대안 | 기대 연수익 | 리스크 | 구현 기간 | 코드 재사용 | 확실성 |
|------|:-----------:|:------:|:---------:|:-----------:|:------:|
| A1. 펀딩모델 추가 | 0-40% | 높음 | 1-2일 | 95% | 낮음 |
| A2. 모멘텀 필터 | 15-50% | 중-높 | 2-3일 | 85% | 중간 |
| **B1. Funding Arb** | **10-30%** | **낮음** | **3-5일** | **60%** | **높음** |
| B2. Cross-Exchange | 5-15% | 낮음 | 1-2주 | 40% | 높음 |
| B3. Hybrid | 20-60% | 높음 | 1주 | 75% | 낮음 |

---

## 6. 추천 로드맵

### Phase 1: 검증 (1-2일) - 즉시 실행

```
[A1] 펀딩레이트 모델을 백테스터에 추가
  → 기존 6 pairs 재백테스트
  → 펀딩 반영 후에도 수익이 남는 페어 확인
  → 결과에 따라:
     수익 > 0 → 현 전략 유지 + A2 모멘텀 필터 추가
     수익 <= 0 → B1 Funding Rate Arb로 피벗
```

### Phase 2a: 현 전략 살릴 수 있으면 (3-5일)

```
1. [A2] 모멘텀 필터 추가
2. 페어 재스크리닝 (펀딩 낮은 페어 우선)
3. Paper Trading 시작 (1개월)
```

### Phase 2b: 피벗이 필요하면 (1주)

```
1. [B1] Funding Rate Arb 프로토타입
2. 히스토리컬 펀딩레이트 백테스트
3. Paper Trading 시작 (2주)
```

### Phase 3: 실거래 준비 (2주)

```
1. Paper Trading 결과 검증
2. 리스크 관리 (position sizing, daily loss limit)
3. 소액 실거래 시작 ($500)
4. 1개월 후 평가
```

---

## 7. 핵심 교훈

| # | 교훈 | 상세 |
|---|------|------|
| 1 | **비용 먼저 확인** | 수익 계산 전에 거래 비용(펀딩, 슬리피지)부터 모델링해야 |
| 2 | **시장 특성 먼저 파악** | Hurst > 0.85인 시장에 mean-reversion = 구조적 불리 |
| 3 | **스크리너 != 수익 예측** | 공적분 통계가 좋아도 OOS 수익과 무관할 수 있음 |
| 4 | **단일 페어 집중 리스크** | UNI/FIL이 전체 수익의 50% = 분산 실패 |
| 5 | **코드 품질 != 전략 품질** | 엔진은 훌륭하나 전략 전제가 잘못되면 의미 없음 |
| 6 | **빠르게 실패하고 피벗** | 6개월 개발보다 2주 프로토타입 + 검증이 효율적 |

---

## 8. 최종 권고

### 즉시 해야 할 것

> **펀딩레이트 비용 모델을 추가하고 재백테스트하라.**
> 이것이 "현 전략을 유지할지, 피벗할지"를 결정하는 유일한 팩트 체크다.

### 가장 유력한 피벗 대안

> **Funding Rate Arbitrage (B1)**
> - 리스크: 낮음 / 수익: 연 10-30% / 확실성: 높음
> - 현재 인프라 60% 재사용 가능
> - 크립토 시장의 구조적 비효율 (양의 펀딩레이트)을 활용

### 병행 연구 가치

> **Momentum-Enhanced Pairs (A2)**
> - 현 전략의 가장 큰 약점(추세 역행)을 보완
> - 기존 코드 85% 재사용

---

## Appendix: 파일 변경 이력

| 날짜 | 파일 | 변경 내용 |
|------|------|----------|
| 2026-02-21 | `core/backtester.py` | BUG-1,2 수정 (P&L, Sharpe) |
| 2026-02-21 | `core/backtester.py` | use_hurst, use_coint_check 플래그 추가 |
| 2026-02-21 | `core/live_trader.py` | BUG-3 수정 (beta-neutral PnL) |
| 2026-02-21 | `config/settings.py` | use_hurst, use_coint_check, top_n_coins=50 등 |
| 2026-02-21 | `main.py` | --no-hurst, --no-confirm, --no-coint 플래그 |
| 2026-02-21 | `core/pair_screener.py` | 필터 통계 로깅 추가 |
| 2026-02-21 | `generate_report.py` | CLI 플래그 지원 |
| 2026-02-21 | `portfolio_analysis.py` | 신규 생성 (6-pair 포트폴리오) |

## Appendix: CLI 사용법

```bash
# 스크리닝
python main.py screen

# 백테스트 (모든 필터 해제)
python main.py backtest COIN_A COIN_B --no-hurst --no-coint --no-confirm

# 포트폴리오 분석
python portfolio_analysis.py

# HTML 리포트
python generate_report.py --no-hurst --no-coint --no-confirm
```
