"""Document the two condition-number conventions used in product comparisons."""

import numpy as np
import pytest

from lidar_wind_toolbox.retrieval.geometry import build_coordinate_matrix
from lidar_wind_toolbox.signal_calc import estimate_condition_number


@pytest.mark.parametrize("directions", [12, 24])
def test_raw_and_column_normalized_geometry_have_different_condition_numbers(
    directions: int,
) -> None:
    azimuth = np.arange(directions) * 360.0 / directions
    geometry = build_coordinate_matrix(azimuth, np.full(directions, 75.0))
    scaled = geometry / np.linalg.norm(geometry, axis=0)

    # The current retrieval uses the raw matrix; historical products use
    # column norms of the full geometry before masking missing beams.
    assert estimate_condition_number(geometry) == pytest.approx(5.27791, abs=1e-4)
    assert estimate_condition_number(scaled) == pytest.approx(1.0, abs=1e-6)


def test_historical_scaling_uses_full_geometry_even_when_a_beam_is_missing() -> None:
    geometry = build_coordinate_matrix(np.arange(12) * 30.0, np.full(12, 75.0))
    available = geometry[:-1]
    full_geometry_scaled = available / np.linalg.norm(geometry, axis=0)
    available_scaled = available / np.linalg.norm(available, axis=0)

    assert estimate_condition_number(full_geometry_scaled) == pytest.approx(1.1547005, abs=1e-6)
    assert estimate_condition_number(available_scaled) == pytest.approx(1.161059, abs=1e-6)
