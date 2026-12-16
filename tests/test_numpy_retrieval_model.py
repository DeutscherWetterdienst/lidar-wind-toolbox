from datetime import datetime, timezone

import numpy as np
import pytest

from lidar_wind_toolbox.domain.calculation.time_grid import build_time_grid
from lidar_wind_toolbox.domain.calculation.types import BeamConsensusResult
from lidar_wind_toolbox.domain.models import (
    LidarScan,
    RetrievalParameters,
    WindRetrievalResult,
)
from lidar_wind_toolbox.domain.models.wind_retrieval_result import calculate_quality


def test_lidar_scan_validates_array_contract() -> None:
    scan = LidarScan(
        time=np.array(["2024-01-01T00:00:00"], dtype="datetime64[s]"),
        azimuth_angle=np.array([0.0]),
        elevation_angle=np.array([75.0]),
        radial_velocity=np.zeros((1, 2)),
        signal_to_noise_ratio=np.ones((1, 2)),
        attenuated_backscatter_beta=np.ones((1, 2)),
        radial_range=np.array([100.0, 200.0]),
        range_bounds=np.array([[75.0, 125.0], [175.0, 225.0]]),
    )
    assert scan.radial_velocity.shape == (1, 2)

    with pytest.raises(ValueError, match="signal_to_noise_ratio"):
        LidarScan(
            time=scan.time,
            azimuth_angle=scan.azimuth_angle,
            elevation_angle=scan.elevation_angle,
            radial_velocity=scan.radial_velocity,
            signal_to_noise_ratio=np.ones((2, 2)),
            attenuated_backscatter_beta=scan.attenuated_backscatter_beta,
            radial_range=scan.radial_range,
            range_bounds=scan.range_bounds,
        )


def test_time_grid_uses_array_bin_assignments() -> None:
    values = np.array(["2024-01-01T00:01:00", "2024-01-01T00:31:00"], dtype="datetime64[s]")
    grid = build_time_grid(
        values,
        datetime(2024, 1, 1, tzinfo=timezone.utc),
        datetime(2024, 1, 2, tzinfo=timezone.utc),
        30,
    )
    assert grid.sample_bin[:2].tolist() == [0, 1]
    assert grid.bounds.shape == (48, 2)
    assert grid.timestamps.shape == (48,)


def test_legacy_parameters_are_typed() -> None:
    parameters = RetrievalParameters.from_legacy_config(
        {
            "NUMBER_OF_DIRECTIONS": "5",
            "AVG_MIN": "10",
            "CNS_RANGE": "3",
            "CNS_PERCENTAGE": "60",
            "SNR_THRESHOLD": "0",
            "N_VRAD_THRESHOLD": "4",
            "CN_THRESHOLD": "100",
            "R2_THRESHOLD": "0.95",
            "EX_AZI": "10, 20",
        },
        gates=2,
    )
    assert parameters.number_of_directions == 5
    assert parameters.averaging_minutes == 10
    assert parameters.excluded_azimuths_degree == (10.0, 20.0)


def test_wind_retrieval_result_owns_and_records_output_arrays() -> None:
    result = WindRetrievalResult(
        time=np.array([1, 2]),
        time_bounds=np.array([[0, 1], [1, 2]]),
        height=np.array([100.0, 200.0]),
        height_bounds=np.array([[75.0, 125.0], [175.0, 225.0]]),
        horizontal_width=np.array([20.0, 40.0]),
    )

    assert result.wind.shape == (2, 2, 3)
    assert result.speed.shape == (2, 2)
    assert np.isnan(result.wind).all()
    assert not result.quality.any()
    assert (result.binary_direction == -999).all()

    consensus = BeamConsensusResult(
        beams=np.array([[1.0, 2.0], [1.1, np.nan], [0.9, 2.1], [1.0, np.nan]]),
        uncertainties=np.zeros((4, 2)),
        snr_out=np.array([[1.0, 2.0], [1.0, np.nan], [1.0, 2.0], [1.0, np.nan]]),
        beta_out=np.array([[1e-6, 2e-6], [1e-6, np.nan], [1e-6, 2e-6], [1e-6, np.nan]]),
        width_out=np.array([[0.4, 0.5], [0.4, np.nan], [0.4, 0.5], [0.4, np.nan]]),
        beam_azimuth=np.zeros(4),
        beam_elevation=np.zeros(4),
    )
    result.record_consensus(0, consensus)
    np.testing.assert_array_equal(result.radial_velocity_count[0], [4, 2])

    with pytest.raises(ValueError, match="shape"):
        from dataclasses import replace

        result.record_consensus(0, replace(consensus, snr_out=np.ones((4, 1))))
    result.record_gate_solution(
        0,
        0,
        wind=np.array([3.0, 2.0, 0.0]),
        wind_uncertainty=np.array([0.1, 0.1, 0.1]),
        speed=3.6,
        speed_uncertainty=0.1,
        direction=236.3,
        direction_uncertainty=1.0,
        r2=0.99,
        condition_number=2.0,
    )

    result.quality[...] = calculate_quality(
        result,
        RetrievalParameters(
            number_of_directions=4,
            averaging_minutes=30,
            consensus_range_mps=3.0,
            consensus_percentage=60.0,
            snr_threshold_db=0.0,
            minimum_radial_velocities=3,
            condition_number_threshold=10.0,
            r2_threshold=0.95,
        ),
    )

    np.testing.assert_allclose(result.wind[0, 0], [3.0, 2.0, 0.0])
    assert result.binary_direction[0, 0] == 15
    np.testing.assert_allclose(result.snr[0], [1.0, 2.0])
    np.testing.assert_allclose(result.snr_min[0], [1.0, 2.0])
    np.testing.assert_allclose(result.snr_max[0], [1.0, 2.0])
    assert result.quality[0, 0]
    assert not result.quality[0, 1]


@pytest.mark.parametrize("include_snr", [False, True])
def test_typed_output_adapter_preserves_product_contract(include_snr: bool) -> None:
    from lidar_wind_toolbox.retrieval.xarray_adapter import wind_result_to_xarray

    result = WindRetrievalResult(
        time=np.array([1]),
        time_bounds=np.array([[0, 1]]),
        height=np.array([100.0, 200.0]),
        height_bounds=np.array([[75.0, 125.0], [175.0, 225.0]]),
        horizontal_width=np.array([20.0, 40.0]),
    )
    actual = wind_result_to_xarray(
        result,
        blindzone_gates=1,
        include_snr=include_snr,
        latitude=52.0,
        longitude=14.0,
        altitude=100.0,
        wavelength=1.552e-6,
    )
    np.testing.assert_array_equal(actual.height, [200.0])
    np.testing.assert_array_equal(actual.height_bnds, [[175.0, 225.0]])
    np.testing.assert_array_equal(actual.time, [1.0])
    np.testing.assert_array_equal(actual.time_bnds, [[0.0, 1.0]])
    assert actual.time.attrs["bounds"] == "time_bnds"
    assert actual.u.item() == -999.0
    assert actual.qwind.item() == 0
    assert actual.lat.item() == 52.0
    assert actual.lon.item() == 14.0
    assert actual.zsl.item() == 100.0
    assert ("snr" in actual) is include_snr
    assert "config" not in actual
    assert "File_Configuration" not in actual.attrs
