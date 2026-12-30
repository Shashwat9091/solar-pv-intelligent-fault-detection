"""
Master configuration for the Unified PV Engine.

Every tunable parameter for all three modules lives here.
Change a value here once — it propagates everywhere.
Parameters are grouped by module and annotated with their
physical meaning and recommended calibration strategy.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass(frozen=True)
class Module1Config:
    """Data Cleaning — Watchdog & Hampel."""

    # --- Watchdog ---
    # Nominal polling cycle in seconds. Used to detect gaps.
    nominal_cycle_s: float = 60.0
    # A gap exceeding this multiple of nominal_cycle_s is flagged
    # as unrecoverable (do not impute; mark as DATA_GAP).
    max_gap_factor: float = 2.0
    # AR imputation: number of past clean values used to fit the
    # autoregressive model for short-gap filling (1–2 cycles).
    ar_order: int = 4

    # --- Hampel filter ---
    # Half-width of the sliding window (full width = 2k+1).
    # At 1-min cadence, k=5 → 11-sample window → ~11 minutes of history.
    hampel_k: int = 5
    # Outlier threshold multiplier. n=3 for Phase 4 cleaning (conservative).
    # Can be re-tuned to n=2.5 here if fault sensitivity is needed.
    hampel_n: float = 3.0
    # 1.4826 makes MAD a consistent estimator of std under Gaussian.
    # Must match the constant used anywhere else MAD is computed.
    mad_scale: float = 1.4826


@dataclass(frozen=True)
class Module2Config:
    """Analytics — Normalization & Feature Engineering."""

    # Temperature coefficient for c-Si modules (per °C above 25°C).
    temp_coeff_gamma: float = -0.004
    # Reference cell temperature for PR_corr computation.
    t_ref_c: float = 25.0
    # Rolling window size (number of 1-min cycles) for per-string stats.
    rolling_window: int = 20
    # Fleet reference statistic: "median" recommended (robust to faults).
    fleet_reference: str = "median"
    # Minimum number of active strings required for the fleet reference
    # to be considered reliable. Below this, cross-sectional features
    # are not computed (dawn/dusk edge case).
    min_active_strings: int = 5
    # Irradiance floor (W/m²) below which ratio metrics are suppressed.
    # 50 W/m² ≈ civil twilight. Set to None to disable.
    irradiance_floor_wm2: Optional[float] = 50.0


@dataclass(frozen=True)
class Module3Config:
    """Fault Detection Engine."""

    # --- Threshold detector ---
    # Minimum current (A) during daylight to consider a string active.
    # Breach → FAST_FAULT immediately (no persistence needed).
    current_floor_a: float = 1.0
    # Minimum P_norm to consider a string producing. Below this the
    # threshold check is suppressed (dawn/dusk).
    p_norm_floor: float = 0.05

    # --- NPDFD ---
    # Deviation threshold θ: δ_i(t) > θ → fault candidate.
    # Start at 0.15 (15% below fleet median); tune via F1 vs Analog alarms.
    npdfd_theta: float = 0.15
    # Fleet transient suppression threshold τ: if more than this fraction
    # of active strings are simultaneously flagged → cloud event, suppress.
    npdfd_tau_fleet: float = 0.40
    # Persistence gate W: require this many consecutive un-suppressed
    # fault-candidate cycles before raising CONFIRMED_FAULT.
    npdfd_persistence_w: int = 5

    # --- CUSUM ---
    # In-control mean for the lower CUSUM on P_norm (healthy = 1.0).
    cusum_mu0: float = 1.0
    # Allowable slack k: typically half the expected fault shift.
    # k=0.07 is sensitive to a 14% drop.
    cusum_k: float = 0.07
    # Decision threshold h: CUSUM score above this triggers FAST_FAULT.
    cusum_h: float = 5.0
    # Reset CUSUM to zero after alarm (prevents alarm from staying latched
    # forever after a real fault is confirmed and cleared).
    cusum_reset_on_alarm: bool = True

    # --- Isolation Forest ---
    # Number of estimators (trees) in the ensemble.
    if_n_estimators: int = 100
    # Contamination fraction: expected proportion of anomalies in the
    # training set. Set conservatively low for clean training data.
    if_contamination: float = 0.05
    # Anomaly score threshold above which a RISK_FLAG is raised.
    # IF scores range 0 (normal) to 1 (anomaly); 0.6 is a moderate threshold.
    if_score_threshold: float = 0.60
    # Minimum number of training samples before the IF model is used.
    if_min_train_samples: int = 500
    # Features used for IF scoring (must match StringFeatureVector field names).
    if_features: tuple = (
        "P_norm", "delta_P", "P_var_cv", "stat_mad", "V_str", "I_str"
    )


@dataclass(frozen=True)
class EngineConfig:
    module1: Module1Config = field(default_factory=Module1Config)
    module2: Module2Config = field(default_factory=Module2Config)
    module3: Module3Config = field(default_factory=Module3Config)


DEFAULT_CONFIG = EngineConfig()
