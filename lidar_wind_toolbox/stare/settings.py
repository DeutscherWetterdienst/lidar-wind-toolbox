"""Typed settings for experimental vertical-stare epsilon retrieval."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StareRetrievalSettings:
    """Numerical settings and input variable names for a stare Level-2 product."""

    averaging_minutes: int = 10
    dv_name: str = "dv"
    intensity_name: str = "intensity"
    range_name: str = "range"
    time_name: str = "time"
    wind_name: str = "wspeed"
    stare_elevation_deg: float = 90.0
    wind_support_elevation_deg: float = 90.0
    snr_limit: float = 5.0
    n_negatives: int = 5
    noise_min: float = 1e-12
    noise_smooth_min: float = 1e-12
    u_min: float = 0.1
    u_time_smooth: int = 6
    u_height_smooth: int = 3
    u_use_median: bool = True
    lags: tuple[int, ...] = (0, 1, 2, 3)
    fit_lags: tuple[int, int] = (1, 3)
    sample_spacing_seconds: float = 6.0
    beam_divergence_half_angle_rad: float = 0.0
    min_sigma2: float = 1e-7
    add_epsilon_uncertainty: bool = False
    epsilon_min_samples: int = 3

    def __post_init__(self) -> None:
        if self.averaging_minutes <= 0:
            raise ValueError("averaging_minutes must be positive")
        if self.sample_spacing_seconds <= 0:
            raise ValueError("sample_spacing_seconds must be positive")
        if self.u_time_smooth < 1 or self.u_height_smooth < 1:
            raise ValueError("wind smoothing windows must be positive")
        if not self.lags or any(lag < 0 for lag in self.lags):
            raise ValueError("lags must contain non-negative values")
        if self.fit_lags[0] < 0 or self.fit_lags[1] < self.fit_lags[0]:
            raise ValueError("fit_lags must be a non-negative increasing pair")
        if self.epsilon_min_samples < 1:
            raise ValueError("epsilon_min_samples must be positive")
