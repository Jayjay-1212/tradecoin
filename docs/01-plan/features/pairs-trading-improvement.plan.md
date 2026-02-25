# Plan: Crypto Pairs Trading Strategy - 진단 및 개선

> Feature: pairs-trading-improvement
> Created: 2026-02-21
> Status: Draft
> Phase: Plan

---

## 1. 프로젝트 개요

**목적**: 헤지펀드의 Statistical Arbitrage(통계적 차익거래) / Pairs Trading 전략을 암호화폐 선물 시장에 적용하여 수익성을 검증하는 프로젝트.

**현재 구현된 전략**: Engle-Granger 공적분 기반 Pairs Trading (v2)
- Kalman Filter 동적 헤지 비율
- Hurst Exponent 레짐 게이팅
- Adaptive Lookback (반감기 연동)
- Volatility Normalization
- Walk-Forward 백테스트 + Grid Search 최적화
- Confirmation Entry (반전 확인 후 진입)

---

## 2. 현재 결과 진단

### 2.1 Screener 결과 분석 (pairs_universe.csv)

| 문제점 | 상세 |
|--------|------|
| **v2 필터 미적용** | CSV에 Hurst, HL_CoV, Vol_Ratio, Score 컬럼이 없음. v1 스크리너로 생성된 결과로 보임 |
| **과도하게 긴 반감기** | 76h~165h (3일~7일). 1H봉 페어 트레이딩에서 반감기가 길수록 수렴 전 레짐 변화 리스크 증가 |
| **경계선 공적분** | 대부분 p-value 0.01~0.09. 견고한 공적분(p<0.01)인 쌍이 극소수 |
| **부적절한 페어 포함** | BCH/XMR (상관도 0.31), BCH/HYPE (상관도 -0.12) - 공적분이 있어도 경제적 논리가 부재 |
| **코인 수 제한** | top_n_coins=20 → C(20,2)=190 조합만 검증. 우주가 너무 작음 |

### 2.2 전략 로직 문제

#### A. P&L 계산 오류 (Critical)
```python
# 현재 코드 (backtester.py:735-750)
def _calc_gross_return(self, entry_idx, exit_idx, direction):
    r_a = (pa_exit - pa_entry) / pa_entry
    r_b = (pb_exit - pb_entry) / pb_entry
    if direction == "short_spread":
        return (-r_a + r_b) / 2    # hedge ratio 미반영!
    else:
        return (r_a - r_b) / 2
```
**문제**: 헤지 비율(β)을 무시하고 단순 1:1 비율로 계산. 실제로는 자본을 β 비율로 배분해야 delta-neutral이 유지됨. 이로 인해 백테스트 수익률이 실제와 괴리.

#### B. Sharpe Ratio 계산 오류
```python
# 현재 코드 (backtester.py:791-793)
sharpe = float(ret_arr.mean() / ret_arr.std()) * np.sqrt(len(ret_arr))
```
**문제**: `sqrt(N_trades)`를 곱하는 것은 연율화가 아님. 올바른 방법은 `mean/std * sqrt(trades_per_year)` 또는 시간 기반 연율화.

#### C. 과도한 필터 중첩
진입까지의 경로: `Hurst < 0.5` → `공적분 유효` → `Z돌파` → `ARMED` → `Confirmation Drop` → `진입`

크립토 시장 특성상:
- Hurst는 대부분 0.5 이상 (추세 편향)
- 공적분 관계가 자주 붕괴
- Confirmation을 기다리는 동안 기회 소멸

→ **결과**: 트레이드 수가 극도로 적거나, 좋은 기회를 놓침

#### D. 라이브 트레이딩 PnL 미구현
```python
# live_trader.py:231
return 0.0  # placeholder – DB join 후 계산
```

#### E. 공적분 검정의 한계
- Engle-Granger는 단일 공적분 벡터만 검출 (Johansen이 더 robust)
- 6개월 lookback은 크립토에서 너무 길 수 있음 (레짐 변화가 빈번)

### 2.3 크립토 시장 적합성 문제

| 주식 Pairs Trading | 크립토 Pairs Trading |
|:---:|:---:|
| 안정적 공적분 (수년) | 공적분 관계 불안정 (수주~수개월) |
| 낮은 변동성 | 극단적 변동성 (일일 10-30%) |
| 명확한 섹터/산업 논리 | 코인 간 경제적 연결고리 불명확 |
| 자금조달 비용 낮음 | 펀딩레이트 변동 큼 |
| 24/5 시장 | 24/7 시장, 주말 유동성 급감 |
| 슬리피지 예측 가능 | 급변 시 슬리피지 폭증 |

---

## 3. 개선 방안 (현재 전략 유지)

### 3.1 즉시 수정 (Bug Fix)

| # | 항목 | 우선순위 | 난이도 |
|---|------|---------|--------|
| F1 | P&L 계산에 hedge ratio 반영 | Critical | 낮음 |
| F2 | Sharpe Ratio 연율화 수정 | High | 낮음 |
| F3 | Live PnL placeholder 구현 | Medium | 중간 |

### 3.2 스크리너 개선

| # | 항목 | 기대 효과 |
|---|------|----------|
| S1 | top_n_coins 20→50으로 확대 (C(50,2)=1,225 조합) | 더 좋은 페어 발굴 가능성 |
| S2 | v2 필터 활성화 (Hurst, HL_CoV, Vol_Ratio) | 불안정 페어 사전 제거 |
| S3 | 반감기 상한 축소 (168h→72h) | 빠른 수렴 페어만 선별 |
| S4 | 공적분 p-value 임계값 강화 (0.10→0.05) | 견고한 쌍만 통과 |
| S5 | Johansen 공적분 검정 추가 (Engle-Granger 보완) | False positive 감소 |
| S6 | 최소 상관도 필터 추가 (0.7 이상) | 경제적 무관 페어 제거 |

### 3.3 백테스트 엔진 개선

| # | 항목 | 기대 효과 |
|---|------|----------|
| B1 | Hurst 임계값 완화 (0.50→0.55 또는 제거) | 크립토 특성 반영, 트레이드 수 증가 |
| B2 | Confirmation entry 선택적 적용 또는 제거 | 진입 타이밍 개선 |
| B3 | 펀딩레이트 비용 모델 추가 | 실제 비용 반영 |
| B4 | 다중 타임프레임 지원 (15m, 4h) | 다양한 전략 테스트 |
| B5 | 롤링 공적분 재검증 강화 (창 축소: 360→168) | 빠른 레짐 변화 감지 |
| B6 | Max holding period 추가 | 교착 상태 포지션 해소 |

### 3.4 리스크 관리 강화

| # | 항목 | 상세 |
|---|------|------|
| R1 | 포트폴리오 레벨 위험 관리 | 전체 페어 동시 노출 한도 |
| R2 | 상관된 페어 간 중복 노출 제한 | 같은 코인이 여러 페어에 포함될 때 |
| R3 | 동적 포지션 사이징 (Kelly Criterion 또는 변동성 기반) | 고정 95% 투입 → 적응적 |
| R4 | 일간/주간 손실 한도 | 연쇄 손실 시 자동 중지 |

---

## 4. 대안 전략 제안

현재 전략(공적분 기반 Pairs Trading)이 크립토에서 근본적 한계가 있을 경우, 동일 인프라를 활용할 수 있는 대안 전략들:

### 4.1 Cross-Exchange / Cross-Venue Arbitrage
- **개념**: 동일 코인의 거래소 간 가격 차이 활용
- **장점**: 공적분 불필요, 리스크 매우 낮음
- **단점**: 수익 기회가 밀리초 단위, 고빈도 인프라 필요
- **적합도**: ★★☆☆☆ (현재 인프라로는 어려움)

### 4.2 Funding Rate Arbitrage
- **개념**: 선물 펀딩레이트 > 0일 때 현물 매수 + 선물 매도 (Cash & Carry)
- **장점**: 방향 중립, 안정적 수익, 현재 인프라 일부 재사용 가능
- **단점**: 자본 효율 낮음, 펀딩레이트 역전 리스크
- **적합도**: ★★★★☆ (구현 용이, 안정적 수익)

### 4.3 Mean Reversion on Spread Ratio (비공적분 접근)
- **개념**: 공적분 검정 대신, 가격 비율(A/B)의 Bollinger Band 또는 Z-score 기반 거래
- **장점**: 공적분 제약 없음, 더 많은 페어 후보
- **단점**: 통계적 근거 약함, 과최적화 위험
- **적합도**: ★★★☆☆ (현재 코드 70% 재사용)

### 4.4 Momentum-Enhanced Pairs Trading (하이브리드)
- **개념**: 기존 평균회귀 + 모멘텀 필터 결합
  - 단기(1-4h): Pairs Trading의 평균회귀 신호
  - 중기(1-7d): 모멘텀 방향과 일치할 때만 진입
- **장점**: 추세장에서의 역행 거래 방지
- **단점**: 구현 복잡도 증가
- **적합도**: ★★★★☆ (현재 코드 확장으로 구현 가능)

### 4.5 Machine Learning 기반 Spread Prediction
- **개념**: LSTM/Transformer로 스프레드 방향 예측 → 시그널 생성
- **장점**: 비선형 관계 포착, 레짐 전환 감지 가능
- **단점**: 과적합 위험 높음, 해석 어려움
- **적합도**: ★★☆☆☆ (완전히 새로운 구현 필요)

### 4.6 Sector/Narrative Pairs Trading
- **개념**: 크립토 섹터(DeFi, L1, AI 등) 내 페어만 거래
- **장점**: 경제적 논리 기반, 공적분 더 안정적
- **단점**: 섹터 정의가 주관적, 유니버스 제한
- **적합도**: ★★★★☆ (스크리너 확장으로 구현 가능)

---

## 5. 추천 실행 로드맵

### Phase 1: 즉시 수정 (1-2일)
1. P&L 계산 버그 수정 (F1)
2. Sharpe Ratio 연율화 수정 (F2)
3. 수정된 코드로 기존 페어 재백테스트 → 실제 성과 재평가

### Phase 2: 스크리너 + 엔진 개선 (3-5일)
1. v2 스크리너 재실행 (S1-S6)
2. 필터 완화 + 파라미터 조정 (B1-B2)
3. 펀딩레이트 비용 모델 추가 (B3)
4. Max holding period 추가 (B6)

### Phase 3: 대안 전략 병행 (1-2주)
1. **Funding Rate Arbitrage** (4.2) 프로토타입
2. **Momentum-Enhanced Pairs** (4.4) 구현
3. 두 전략 간 성과 비교

### Phase 4: 리스크 관리 + 라이브 (1주)
1. 포트폴리오 리스크 관리 (R1-R4)
2. Live PnL 구현 (F3)
3. Paper trading 검증

---

## 6. 성공 기준

| 지표 | 현재 추정 | 목표 |
|------|----------|------|
| OOS Sharpe Ratio | < 0.5 (추정) | > 1.0 |
| Win Rate | 불명 | > 55% |
| Max Drawdown | 불명 | < -15% |
| 월 평균 수익률 | 불명 (아마 음수) | > 2% |
| 평균 거래 보유기간 | 수일 | 2-48h |
| 연간 거래 횟수 | 매우 적음 | > 100회/페어 |

---

## 7. 결론

현재 전략의 핵심 문제는:

1. **P&L 계산 버그**로 인한 결과 왜곡 → 실제 성과를 모르는 상태
2. **크립토 시장 특성 미반영** → 공적분이 주식보다 불안정
3. **과도한 보수적 필터** → 기회 부족
4. **긴 반감기 페어 위주** → 레짐 변화에 취약

**권장**: Phase 1 버그 수정 후 재평가 → 결과에 따라 전략 개선 또는 대안 전략으로 피벗
