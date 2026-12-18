"""The input beam velocities correspond to a known (u, v, w) vector."""

import numpy as np
import pytest

from lidar_wind_toolbox.domain.calculation.retrieval import solve_for_one_gate
from lidar_wind_toolbox.domain.calculation.types import BeamConsensusResult
from lidar_wind_toolbox.domain.models import RetrievalParameters, WindRetrievalResult


def make_gate_inputs() -> tuple[
    BeamConsensusResult, np.ndarray, RetrievalParameters, WindRetrievalResult
]:
    # Four rays: east, north, vertical, east. Values give wind (3, 4, 2) m/s.
    geometry = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]])
    beams = np.array([[3.0], [4.0], [2.0], [3.0]])
    consensus = BeamConsensusResult(
        beams=beams,
        uncertainties=np.full((4, 1), 0.2),
        snr_out=np.ones((4, 1)),
        beta_out=np.ones((4, 1)),
        width_out=np.ones((4, 1)),
        beam_azimuth=np.array([90.0, 0.0, 0.0, 90.0]),
        beam_elevation=np.array([0.0, 0.0, 90.0, 0.0]),
    )
    parameters = RetrievalParameters(
        number_of_directions=4,
        averaging_minutes=10,
        consensus_range_mps=3,
        consensus_percentage=60,
        snr_threshold_db=0,
        minimum_radial_velocities=3,
        condition_number_threshold=10,
        r2_threshold=0.95,
    )
    result = WindRetrievalResult(
        time=np.array([600]),
        time_bounds=np.array([[0, 600]]),
        height=np.array([100.0]),
        height_bounds=np.array([[75.0, 125.0]]),
        horizontal_width=np.array([50.0]),
    )
    return consensus, geometry, parameters, result


def test_solve_gate_recovers_wind_and_uncertainty() -> None:
    consensus, geometry, parameters, result = make_gate_inputs()
    solve_for_one_gate(consensus, 0, geometry, parameters, result, 0, np.isfinite(consensus.beams))

    np.testing.assert_allclose(result.wind[0, 0], [3.0, 4.0, 2.0], atol=1e-12)
    np.testing.assert_allclose(result.wind_uncertainty[0, 0], [0.2 / np.sqrt(2), 0.2, 0.2])
    assert result.speed[0, 0] == pytest.approx(5.0)
    assert result.direction[0, 0] == pytest.approx(216.86989764584402)
    assert result.r2[0, 0] == pytest.approx(1.0)
    assert result.condition_number[0, 0] == pytest.approx(1.0)


def test_condition_number_uses_full_geometry_before_missing_beam_is_removed() -> None:
    from lidar_wind_toolbox.retrieval.geometry import build_coordinate_matrix

    _, _, parameters, result = make_gate_inputs()
    azimuth = np.arange(12) * 30.0
    geometry = build_coordinate_matrix(azimuth, np.full(12, 75.0))
    beams = (geometry @ np.array([3.0, 4.0, 2.0]))[:, None]
    consensus = BeamConsensusResult(
        beams=beams,
        uncertainties=np.full((12, 1), 0.2),
        snr_out=np.ones((12, 1)),
        beta_out=np.ones((12, 1)),
        width_out=np.ones((12, 1)),
        beam_azimuth=azimuth,
        beam_elevation=np.full(12, 75.0),
    )
    valid = np.ones((12, 1), dtype=bool)
    valid[-1] = False
    solve_for_one_gate(consensus, 0, geometry, parameters, result, 0, valid)

    np.testing.assert_allclose(result.wind[0, 0], [3.0, 4.0, 2.0], atol=1e-12)
    assert result.condition_number[0, 0] == pytest.approx(1.1547005, abs=1e-6)


def test_condition_number_rejects_zero_geometry_column() -> None:
    consensus, geometry, parameters, result = make_gate_inputs()
    geometry[:, 2] = 0
    solve_for_one_gate(consensus, 0, geometry, parameters, result, 0, np.isfinite(consensus.beams))

    assert np.isinf(result.condition_number[0, 0])


def test_solve_gate_requires_at_least_three_valid_beams() -> None:
    consensus, geometry, parameters, result = make_gate_inputs()
    valid = np.array([[True], [True], [False], [False]])
    solve_for_one_gate(consensus, 0, geometry, parameters, result, 0, valid)

    assert np.isnan(result.wind[0, 0]).all()
    assert np.isnan(result.speed[0, 0])


def test_solve_gate_respects_stricter_minimum_beam_count() -> None:
    from dataclasses import replace

    consensus, geometry, parameters, result = make_gate_inputs()
    parameters = replace(parameters, minimum_radial_velocities=4)
    valid = np.array([[True], [True], [True], [False]])
    solve_for_one_gate(consensus, 0, geometry, parameters, result, 0, valid)

    assert np.isnan(result.wind[0, 0]).all()
