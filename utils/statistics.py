"""
통계 유틸 – 공적분 검정, 반감기, Z-score 계산
모든 수식은 Engle-Granger 2-step 방법론을 따른다.

v2 추가: Kalman Filter hedge ratio, Hurst exponent, Rolling volatility
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint


# ──────────────────────────────────────────────
# 1. OLS 헤지 비율(β) 추정
# ──────────────────────────────────────────────
def calc_hedge_ratio(y: pd.Series, x: pd.Series) -> float:
    """
    y = α + β·x + ε  →  β 반환
    OLS with constant term.
    """
    x_const = sm.add_constant(x.values)
    model = sm.OLS(y.values, x_const).fit()
    return float(model.params[1])


# ──────────────────────────────────────────────
# 1b. Kalman Filter 헤지 비율 (bar-by-bar 적응)
# ──────────────────────────────────────────────
def calc_kalman_hedge_ratio(
    y: np.ndarray | pd.Series,
    x: np.ndarray | pd.Series,
    delta: float = 1e-4,
    ve: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Kalman Filter로 bar-by-bar hedge ratio 추정.
    2-state (intercept, beta) random walk model.

    Observation: y_t = [1, x_t] · [intercept_t, beta_t]' + noise
    State transition: theta_t = theta_{t-1} + w_t  (random walk)

    Parameters
    ----------
    y, x : price series (same length)
    delta : state transition variance (controls adaptation speed)
    ve : observation noise variance

    Returns
    -------
    (betas, intercepts) : np.ndarray, np.ndarray
        bar-by-bar estimates. Causal (no look-ahead).
    """
    y_arr = np.asarray(y, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    n = len(y_arr)

    # State: [intercept, beta]
    theta = np.zeros(2)  # initial state
    P = np.eye(2) * 1.0  # initial covariance
    R = np.eye(2) * delta  # state noise covariance
    Ve = ve  # observation noise

    betas = np.zeros(n)
    intercepts = np.zeros(n)

    for t in range(n):
        # Observation vector
        F = np.array([1.0, x_arr[t]])

        # Predict
        # theta_pred = theta (random walk, no change)
        P_pred = P + R

        # Update
        y_hat = F @ theta
        e = y_arr[t] - y_hat  # innovation
        S = F @ P_pred @ F + Ve  # innovation variance
        K = P_pred @ F / S  # Kalman gain

        theta = theta + K * e
        P = P_pred - np.outer(K, F) @ P_pred

        intercepts[t] = theta[0]
        betas[t] = theta[1]

    return betas, intercepts


# ──────────────────────────────────────────────
# 2. 스프레드 생성 (v2: Kalman array + vol normalization 지원)
# ──────────────────────────────────────────────
def calc_spread(
    y: pd.Series,
    x: pd.Series,
    hedge_ratio: float | np.ndarray,
    vol_y: pd.Series | None = None,
    vol_x: pd.Series | None = None,
) -> pd.Series:
    """
    spread 계산.

    - hedge_ratio: float (OLS) 또는 np.ndarray (Kalman, bar-by-bar)
    - vol_y, vol_x 제공 시: (y/vol_y) - beta*(x/vol_x)  (변동성 정규화)
    - None이면 기존: y - beta*x (하위 호환)
    """
    if vol_y is not None and vol_x is not None:
        # 변동성 정규화: 0 또는 NaN 방지
        vy = vol_y.replace(0, np.nan).ffill().bfill()
        vx = vol_x.replace(0, np.nan).ffill().bfill()
        y_norm = y / vy
        x_norm = x / vx
        spread = y_norm - hedge_ratio * x_norm
    else:
        spread = y - hedge_ratio * x

    if isinstance(spread, np.ndarray):
        spread = pd.Series(spread, index=y.index)
    return spread


# ──────────────────────────────────────────────
# 3. 공적분 검정 (Engle-Granger)
# ──────────────────────────────────────────────
def engle_granger_coint(
    y: pd.Series,
    x: pd.Series,
) -> tuple[float, float]:
    """
    Returns (t_stat, p_value).
    statsmodels.tsa.stattools.coint 는 내부적으로
    Engle-Granger 2-step(잔차 ADF) 검정을 수행한다.
    """
    t_stat, p_value, _ = coint(y.values, x.values)
    return float(t_stat), float(p_value)


# ──────────────────────────────────────────────
# 4. 반감기 (Ornstein-Uhlenbeck Half-life)
# ──────────────────────────────────────────────
def calc_halflife(spread: pd.Series) -> float:
    """
    OU 프로세스: Δs_t = θ·(μ - s_{t-1}) + ε
    → 반감기 = -ln(2) / ln(1 + θ)  ≈  -ln(2) / θ  (θ가 작을 때)

    OLS:  Δs = λ·s_{t-1} + ε  에서 λ < 0 이면 mean-reverting.
    half-life = -ln(2) / λ
    """
    spread_lag = spread.shift(1).dropna()
    spread_diff = spread.diff().dropna()
    # 인덱스 정렬
    idx = spread_lag.index.intersection(spread_diff.index)
    spread_lag = spread_lag.loc[idx]
    spread_diff = spread_diff.loc[idx]

    x = sm.add_constant(spread_lag.values)
    model = sm.OLS(spread_diff.values, x).fit()
    lam = model.params[1]

    if lam >= 0:
        return np.inf  # 평균 회귀성 없음
    return float(-np.log(2) / lam)


# ──────────────────────────────────────────────
# 5. 롤링 Z-score
# ──────────────────────────────────────────────
def calc_zscore(
    spread: pd.Series,
    window: int,
) -> pd.Series:
    """
    z = (spread - rolling_mean) / rolling_std
    """
    mu = spread.rolling(window=window).mean()
    sigma = spread.rolling(window=window).std(ddof=1)
    return (spread - mu) / sigma


# ──────────────────────────────────────────────
# 6. Hurst Exponent (R/S method)
# ──────────────────────────────────────────────
def calc_hurst_exponent(series: pd.Series | np.ndarray, max_lag: int | None = None) -> float:
    """
    R/S method로 Hurst exponent 계산.
    H < 0.5 = mean-reverting, H = 0.5 = random walk, H > 0.5 = trending.

    lag sizes: [8, 16, 32, ...], OLS on log-log plot.
    """
    s = np.asarray(series, dtype=np.float64)
    s = s[~np.isnan(s)]
    n = len(s)
    if n < 20:
        return 0.5  # 데이터 부족 시 random walk 가정

    if max_lag is None:
        max_lag = n // 2

    # lag sizes: powers of 2 starting from 8
    lags = []
    lag = 8
    while lag <= max_lag:
        lags.append(lag)
        lag *= 2

    if len(lags) < 2:
        return 0.5

    rs_values = []
    for lag in lags:
        rs_list = []
        n_chunks = n // lag
        if n_chunks == 0:
            continue
        for k in range(n_chunks):
            chunk = s[k * lag : (k + 1) * lag]
            mean_chunk = chunk.mean()
            deviate = np.cumsum(chunk - mean_chunk)
            R = deviate.max() - deviate.min()
            S = chunk.std(ddof=1)
            if S > 0:
                rs_list.append(R / S)
        if rs_list:
            rs_values.append(np.mean(rs_list))
        else:
            rs_values.append(np.nan)

    # filter valid
    valid = [(l, r) for l, r in zip(lags, rs_values) if not np.isnan(r) and r > 0]
    if len(valid) < 2:
        return 0.5

    log_lags = np.log([v[0] for v in valid])
    log_rs = np.log([v[1] for v in valid])

    # OLS on log-log
    x = sm.add_constant(log_lags)
    model = sm.OLS(log_rs, x).fit()
    hurst = float(model.params[1])

    # clamp to [0, 1]
    return max(0.0, min(1.0, hurst))


# ──────────────────────────────────────────────
# 7. Rolling Hurst Exponent
# ──────────────────────────────────────────────
def calc_rolling_hurst(
    spread: pd.Series,
    window: int = 168,
    step: int = 1,
) -> pd.Series:
    """
    Rolling Hurst exponent.
    step > 1로 성능 최적화, ffill로 빈 구간 채움.
    """
    n = len(spread)
    hurst_vals = pd.Series(np.nan, index=spread.index)

    for i in range(window, n, step):
        chunk = spread.iloc[i - window : i]
        hurst_vals.iloc[i] = calc_hurst_exponent(chunk)

    # ffill로 step 사이 구간 채움
    hurst_vals = hurst_vals.ffill()
    return hurst_vals


# ──────────────────────────────────────────────
# 8. Rolling Volatility (log returns std)
# ──────────────────────────────────────────────
def calc_rolling_volatility(
    price: pd.Series,
    window: int = 168,
) -> pd.Series:
    """Rolling std of log returns."""
    log_ret = np.log(price / price.shift(1))
    return log_ret.rolling(window=window).std(ddof=1)


# ──────────────────────────────────────────────
# 9. Rolling Rate of Change (momentum)
# ──────────────────────────────────────────────
def calc_rolling_roc(prices: pd.Series, window: int) -> np.ndarray:
    """Rolling Rate of Change: (price[i] / price[i - window]) - 1"""
    roc = prices / prices.shift(window) - 1.0
    return roc.to_numpy(dtype=np.float64)
