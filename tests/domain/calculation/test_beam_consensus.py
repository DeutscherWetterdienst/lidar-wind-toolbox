"""Small scan examples for direction grouping and consensus selection."""

from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from lidar_wind_toolbox.domain.calculation.consensus import beam_consensus
from lidar_wind_toolbox.domain.calculation.retrieval import retrieve_array
from lidar_wind_toolbox.domain.models import LidarScan, RetrievalMethod, RetrievalParameters


def make_scan() -> LidarScan:
    # Three samples each at four horizontal directions and one vertical beam.
    azimuth = np.repeat([0.0, 90.0, 180.0, 270.0, 0.0], 3)
    elevation = np.repeat([60.0, 60.0, 60.0, 60.0, 90.0], 3)
    values = np.repeat([1.0, 2.0, 3.0, 4.0, 5.0], 3)[:, None]
    return LidarScan(
        time=np.arange(len(azimuth)).astype("datetime64[s]"),
        azimuth_angle=azimuth,
        elevation_angle=elevation,
        radial_range=np.array([100.0]),
        range_bounds=np.array([[75.0, 125.0]]),
        radial_velocity=values,
        signal_to_noise_ratio=np.full_like(values, 2.0),
        attenuated_backscatter_beta=np.full_like(values, 1e-6),
        spectral_width=np.full_like(values, 0.3),
        bandwidth=20.0,
    )


def make_parameters() -> RetrievalParameters:
    return RetrievalParameters(
        number_of_directions=5,
        horizontal_directions=4,
        averaging_minutes=10,
        consensus_range_mps=0.5,
        consensus_percentage=60,
        snr_threshold_db=0,
        minimum_radial_velocities=3,
        condition_number_threshold=10,
        r2_threshold=0.95,
        azimuth_offset_degree=20,
    )


def test_groups_corrected_horizontal_directions_and_vertical_beam() -> None:
    scan = make_scan()
    result = beam_consensus(
        scan, np.arange(scan.time.size), make_parameters(), RetrievalMethod.STANDARD_VAD
    )

    np.testing.assert_allclose(result.beam_azimuth, [20, 110, 200, 290, 0])
    np.testing.assert_allclose(result.beam_elevation, [60, 60, 60, 60, 90])
    np.testing.assert_allclose(result.beams[:, 0], [1, 2, 3, 4, 5])
    np.testing.assert_allclose(result.uncertainties[:, 0], 0)
    np.testing.assert_allclose(result.snr_out[:, 0], 2)
    np.testing.assert_allclose(result.width_out[:, 0], 0.3)


def test_excluded_azimuth_is_applied_after_bearing_correction() -> None:
    scan = make_scan()
    params = replace(make_parameters(), excluded_azimuths_degree=(110.0,))
    result = beam_consensus(scan, np.arange(scan.time.size), params, RetrievalMethod.STANDARD_VAD)

    np.testing.assert_allclose(result.beam_azimuth, [20, 200, 290, 0])
    np.testing.assert_allclose(result.beams[:, 0], [1, 3, 4, 5])


def test_consensus_rejects_a_velocity_outlier() -> None:
    scan = make_scan()
    scan.radial_velocity[:3, 0] = [1.0, 1.1, 9.0]
    result = beam_consensus(
        scan, np.arange(scan.time.size), make_parameters(), RetrievalMethod.STANDARD_VAD
    )

    assert result.beams[0, 0] == pytest.approx(1.05)
    assert result.uncertainties[0, 0] == pytest.approx(0.05)


@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
def test_insufficient_signal_marks_direction_as_missing() -> None:
    scan = make_scan()
    scan.signal_to_noise_ratio[:2, 0] = 0
    result = beam_consensus(
        scan, np.arange(scan.time.size), make_parameters(), RetrievalMethod.STANDARD_VAD
    )

    assert np.isnan(result.beams[0, 0])
    assert np.isnan(result.uncertainties[0, 0])
    np.testing.assert_allclose(result.beams[1:, 0], [2, 3, 4, 5])


def test_insufficient_horizontal_directions_produce_no_beams() -> None:
    scan = make_scan()
    params = replace(make_parameters(), horizontal_directions=2)
    result = beam_consensus(scan, np.arange(scan.time.size), params, RetrievalMethod.STANDARD_VAD)

    assert result.beams.shape == (0, 1)
    assert result.beam_azimuth.size == 0


@pytest.mark.parametrize("method", [RetrievalMethod.STANDARD_VAD, RetrievalMethod.WINDCUBE_DBS])
def test_retrieve_array_recovers_known_wind_and_marks_empty_bin(method: RetrievalMethod) -> None:
    scan = make_scan()
    # At 60° elevation the horizontal projection is 1/2: for wind (4, 6, 0),
    # north/east/south/west rays measure (3, 2, -3, -2); the vertical ray is 0.
    scan.radial_velocity[:, 0] = np.repeat([3.0, 2.0, -3.0, -2.0, 0.0], 3)
    params = replace(make_parameters(), azimuth_offset_degree=0)

    result = retrieve_array(scan, params, datetime(1970, 1, 1), datetime(1970, 1, 1, 0, 20), method)

    np.testing.assert_allclose(result.wind[0, 0], [4.0, 6.0, 0.0], atol=1e-6)
    assert result.speed[0, 0] == pytest.approx(np.sqrt(52))
    assert result.radial_velocity_count[0, 0] == 5
    assert result.quality[0, 0]
    assert np.isnan(result.wind[1, 0]).all()
    assert not result.quality[1, 0]
    assert result.binary_direction[1, 0] == -999
