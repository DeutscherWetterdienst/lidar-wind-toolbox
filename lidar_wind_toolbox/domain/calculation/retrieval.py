"""NumPy retrieval calculations operating on domain models."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from numpy import dtype, ndarray

from lidar_wind_toolbox.domain.calculation.beam_geometry import (
    calculate_height_bounds,
    calculate_width,
    extract_or_calculate_heights,
)
from lidar_wind_toolbox.domain.calculation.consensus import beam_consensus
from lidar_wind_toolbox.domain.calculation.solver import calculate_r2, solve_retrieval
from lidar_wind_toolbox.domain.calculation.time_grid import build_time_grid
from lidar_wind_toolbox.domain.calculation.types import BeamConsensusResult
from lidar_wind_toolbox.domain.models import (
    LidarScan,
    RetrievalMethod,
    RetrievalParameters,
    TimeGrid,
    WindRetrievalResult,
)
from lidar_wind_toolbox.domain.models.wind_retrieval_result import calculate_quality
from lidar_wind_toolbox.retrieval.geometry import build_coordinate_matrix, uvw_2_dir, uvw_2_spd
from lidar_wind_toolbox.signal_calc import estimate_condition_number


def retrieve_array(
    scan: LidarScan,
    parameters: RetrievalParameters,
    start_datetime: datetime,
    end_datetime: datetime,
    method: RetrievalMethod,
) -> WindRetrievalResult:
    # Todo: Should be only between to and from date
    time_grid = build_time_grid(
        scan.time,
        start_datetime,
        end_datetime,
        parameters.averaging_minutes,
        parameters.utc_offset_hours,
    )
    result = prepare_result_from_scan(time_grid, scan)

    for time_index in range(result.time.size):
        solve_for_one_time_step(time_grid, method, parameters, result, scan, time_index)

    qualities = calculate_quality(result, parameters)
    result.quality[...] = qualities
    result.component_quality[...] = result.quality[..., None]

    return result


def prepare_result_from_scan(grid: TimeGrid, scan: LidarScan) -> WindRetrievalResult:
    elevation_angles = np.nanmedian(scan.elevation_angle[scan.elevation_angle < 89])
    heights = extract_or_calculate_heights(
        elevation_angles, scan.radial_range, scan.height_above_instrument
    )
    height_bounds = calculate_height_bounds(elevation_angles, scan.range_bounds)
    width = calculate_width(elevation_angles, scan.radial_range)

    result = WindRetrievalResult(
        time=grid.timestamps,
        time_bounds=grid.bounds,
        height=heights,
        height_bounds=height_bounds,
        horizontal_width=width,
    )
    return result


def solve_for_one_time_step(
    grid: TimeGrid,
    method: RetrievalMethod,
    parameters: RetrievalParameters,
    result: WindRetrievalResult,
    scan: LidarScan,
    time_index: int,
) -> None:
    gates = scan.radial_velocity.shape[1]

    # Find relevant rays for the time step for each azimuth
    rays = np.flatnonzero(grid.sample_bin == time_index)
    if not rays.size:
        return

    # For one 10 minute time range
    # * for each : the averaged wind measurement x gate height
    # # of rays x # of gates
    consensus_result = beam_consensus(scan, rays, parameters, method)

    if not len(consensus_result.beams):
        return

    result.record_consensus(time_index, consensus_result)
    valid = np.isfinite(consensus_result.beams)

    azimuth = consensus_result.beam_azimuth
    elevation = consensus_result.beam_elevation
    geometry = build_coordinate_matrix(azimuth, elevation)

    for gate_index in range(gates):
        solve_for_one_gate(
            consensus_result, gate_index, geometry, parameters, result, time_index, valid
        )


def solve_for_one_gate(
    consensus_result: BeamConsensusResult,
    gate_index: int,
    geometry: ndarray[tuple[Any, ...]],
    parameters: RetrievalParameters,
    result: WindRetrievalResult,
    time_index: int,
    valid: ndarray[tuple[Any, ...], dtype[Any]],
) -> None:
    good = valid[:, gate_index]
    if good.sum() < max(3, parameters.minimum_radial_velocities):
        return

    matrix = geometry[good]
    values = consensus_result.beams[good, gate_index]
    consensus_uncertainties = consensus_result.uncertainties[good, gate_index]

    estimate, uncertainties = solve_retrieval(matrix, values, consensus_uncertainties)

    current_r2 = calculate_r2(estimate, matrix, values)
    # Historical quality thresholds apply to column-normalized full geometry.
    # Normalize before selecting gate-specific beams, as missing beams must not
    # change the scale used for the remaining directions.
    norms = np.linalg.norm(geometry, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        current_condition_number = np.inf
    else:
        current_condition_number = estimate_condition_number((geometry / norms)[good])
    current_speed, current_speed_uncertainty = tuple(uvw_2_spd(estimate, uncertainties).values())
    current_direction, current_direction_uncertainty = tuple(
        uvw_2_dir(estimate, uncertainties).values()
    )

    result.record_gate_solution(
        time_index,
        gate_index,
        wind=estimate,
        wind_uncertainty=uncertainties,
        speed=current_speed,
        speed_uncertainty=current_speed_uncertainty,
        direction=current_direction,
        direction_uncertainty=current_direction_uncertainty,
        r2=current_r2,
        condition_number=current_condition_number,
    )
