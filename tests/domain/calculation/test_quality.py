"""Quality decisions for solved wind at individual height gates."""

import numpy as np

from lidar_wind_toolbox.domain.models import RetrievalParameters, WindRetrievalResult
from lidar_wind_toolbox.domain.models.wind_retrieval_result import calculate_quality


def test_quality_requires_a_solution_and_all_thresholds() -> None:
    result = WindRetrievalResult(
        time=np.array([600]),
        time_bounds=np.array([[0, 600]]),
        height=np.arange(5, dtype=float),
        height_bounds=np.zeros((5, 2)),
        horizontal_width=np.ones(5),
    )
    parameters = RetrievalParameters(
        number_of_directions=4,
        averaging_minutes=10,
        consensus_range_mps=3,
        consensus_percentage=60,
        snr_threshold_db=0,
        minimum_radial_velocities=3,
        condition_number_threshold=2,
        r2_threshold=0.9,
    )
    # First gate is exactly on each threshold. The others fail one criterion each.
    result.speed[0] = [5.0, np.nan, 5.0, 5.0, 5.0]
    result.radial_velocity_count[0] = [3, 3, 2, 3, 3]
    result.condition_number[0] = [2.0, 2.0, 2.0, 2.01, 2.0]
    result.r2[0] = [0.9, 0.9, 0.9, 0.9, 0.89]

    np.testing.assert_array_equal(
        calculate_quality(result, parameters), [[True, False, False, False, False]]
    )
