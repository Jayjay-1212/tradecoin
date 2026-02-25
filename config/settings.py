"""
전역 설정 – 환경 변수 또는 .env 파일로 오버라이드 가능
"""
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExchangeConfig:
    api_key: str = os.getenv("BINANCE_API_KEY", "")
    api_secret: str = os.getenv("BINANCE_API_SECRET", "")
    sandbox: bool = False  # True → testnet (공개 데이터 조회에는 False 사용)


@dataclass(frozen=True)
class ScreenerConfig:
    top_n_coins: int = 50
    timeframe: str = "1h"
    lookback_days: int = 180          # 6개월
    coint_pvalue_threshold: float = 0.10
    top_pairs: int = 100
    min_halflife: float = 2.0         # 1h봉 기준 최소 (2봉 = 2시간)
    max_halflife: float = 168.0       # 1h봉 기준 최대 (168봉 = 1주일)
    min_spread_amplitude: float = 3.0 # 비용 대비 최소 스프레드 진폭 배수
    # v2 추가 필터 (크립토 현실 반영하여 완화)
    max_hurst: float = 1.01           # 비활성화 (크립토: Hurst 항상 > 0.85)
    max_halflife_cov: float = 0.60    # HL CoV > 60% 페어 제거
    max_volatility_ratio: float = 3.0 # 변동성 비율 > 3.0 제거
    halflife_cov_windows: int = 3     # CoV 계산용 서브윈도우 수


@dataclass(frozen=True)
class BacktestConfig:
    lookback_window: int = 60         # Z-score 롤링 윈도우 (60 x 1h = 60시간)
    entry_z: float = 2.0
    exit_z: float = 0.5              # 조기 청산 (75% 수익 확보)
    stop_z: float = 3.5
    maker_fee: float = 0.0002        # 0.02 %
    taker_fee: float = 0.0005        # 0.05 %
    slippage: float = 0.0005         # 0.05 %
    initial_capital: float = 10_000.0
    position_size_pct: float = 0.95   # 자본 대비 투입 비율
    # Rolling Walk-Forward
    min_train_bars: int = 1440        # 최소 학습 기간 (1440 x 1h = 2개월)
    refit_interval_bars: int = 360    # 헤지 비율 재적합 주기 (360 x 1h = 2주)
    # Stop-loss cooldown
    stop_cooldown_bars: int = 24      # 손절 후 재진입 대기 (24시간)
    # Rolling cointegration check
    use_coint_check: bool = True      # 롤링 공적분 체크 온/오프
    coint_check_window: int = 360     # 공적분 검증 윈도우 (2주)
    coint_check_pvalue: float = 0.10  # 공적분 유효 p-value 임계값
    # Confirmation entry (반전 확인 후 진입)
    confirm_drop: float = 0.5         # 피크 대비 z가 이만큼 되돌아와야 진입 확인
    arm_timeout_bars: int = 48        # 확인 대기 최대 시간 (48h)
    # ── v2: Kalman Filter ──
    kalman_delta: float = 1e-4        # state transition variance
    kalman_ve: float = 1e-3           # observation noise
    use_kalman: bool = True           # Kalman vs OLS 토글
    # ── v2: Hurst regime gating ──
    use_hurst: bool = True            # Hurst 게이팅 온/오프
    hurst_window: int = 168           # 1주일
    hurst_threshold: float = 0.50     # H >= 0.5면 진입 차단
    hurst_step: int = 6              # 매 6봉마다 계산 (성능)
    # ── v2: Adaptive lookback ──
    adaptive_lookback: bool = True
    min_lookback: int = 20
    max_lookback: int = 240
    halflife_calc_window: int = 360
    # ── v2: Volatility normalization ──
    vol_normalize: bool = True
    vol_window: int = 168
    # ── v2: Funding rate cost model ──
    funding_rate_8h: float = 0.0001   # 0.01% per 8h per leg (Binance default)
    use_funding: bool = True          # 펀딩레이트 비용 반영 여부
    # ── v2: Momentum filter ──
    use_momentum_filter: bool = False # 모멘텀 필터 온/오프
    momentum_window: int = 168        # 모멘텀 측정 윈도우 (168h = 7일)
    momentum_threshold: float = 0.0   # 최소 상대 모멘텀 임계값 (0 = 방향만 체크)


@dataclass(frozen=True)
class LiveConfig:
    order_size_usd: float = 500.0     # 한 쪽(leg) 기준 달러 노출
    ws_reconnect_delay: float = 5.0
    z_update_interval: float = 1.0    # 초
    entry_z: float = 2.0
    exit_z: float = 0.5              # 조기 청산 (BacktestConfig와 동일)
    stop_z: float = 3.5
    lookback_window: int = 60         # BacktestConfig와 동일


@dataclass(frozen=True)
class PaperConfig:
    initial_capital: float = 10_000.0
    position_size_pct: float = 0.95
    poll_interval_sec: float = 60.0   # 새 캔들 체크 주기 (초)
    warmup_bars: int = 240            # 시작 시 히스토리 로드
    # 비용 모델
    maker_fee: float = 0.0002
    taker_fee: float = 0.0005
    slippage: float = 0.0005
    funding_rate_8h: float = 0.0001
    use_funding: bool = True
    # 신호 기본값 (페어별 JSON으로 오버라이드)
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 3.5
    confirm_drop: float = 0.5
    arm_timeout_bars: int = 48
    stop_cooldown_bars: int = 24
    lookback_window: int = 60
    # Kalman
    kalman_delta: float = 1e-4
    kalman_ve: float = 1e-3
    use_kalman: bool = True
    # Hurst
    use_hurst: bool = False           # 크립토에서 무용 -> OFF
    hurst_window: int = 168
    hurst_threshold: float = 0.50
    hurst_step: int = 6
    # Adaptive lookback
    adaptive_lookback: bool = True
    min_lookback: int = 20
    max_lookback: int = 240
    halflife_calc_window: int = 360
    # Vol normalization
    vol_normalize: bool = True
    vol_window: int = 168
    # Coint check
    use_coint_check: bool = False     # 블로킹 이슈 -> OFF
    coint_check_window: int = 360
    coint_check_pvalue: float = 0.10
    # 출력
    state_file: str = "data/paper_state.json"
    trade_log_dir: str = "data/paper_trades"


@dataclass
class Settings:
    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    screener: ScreenerConfig = field(default_factory=ScreenerConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    paper: PaperConfig = field(default_factory=PaperConfig)
    db_path: str = "data/trading.db"


settings = Settings()
