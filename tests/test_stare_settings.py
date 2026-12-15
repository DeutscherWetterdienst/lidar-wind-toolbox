import pytest

from lidar_wind_toolbox.stare.settings import StareRetrievalSettings


def test_stare_settings_use_legacy_processing_defaults() -> None:
    settings = StareRetrievalSettings()
    assert settings.averaging_minutes == 10
    assert settings.u_time_smooth == 6
    assert settings.wind_support_elevation_deg == 90
    assert settings.lags == (0, 1, 2, 3)
    assert settings.fit_lags == (1, 3)
    assert not settings.add_epsilon_uncertainty


@pytest.mark.parametrize(
    "overrides",
    [
        {"averaging_minutes": 0},
        {"sample_spacing_seconds": 0},
        {"u_time_smooth": 0},
        {"u_height_smooth": 0},
        {"lags": ()},
        {"lags": (-1, 0)},
        {"fit_lags": (3, 1)},
        {"epsilon_min_samples": 0},
    ],
)
def test_stare_settings_reject_invalid_values(overrides: dict) -> None:
    with pytest.raises(ValueError):
        StareRetrievalSettings(**overrides)
