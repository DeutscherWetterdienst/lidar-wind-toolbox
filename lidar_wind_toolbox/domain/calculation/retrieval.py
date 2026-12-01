"""NumPy retrieval calculations operating on domain models."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from numpy import dtype, ndarray
from numpy.lib._function_base_impl import _InexactTimeT

from lidar_wind_toolbox.domain.calculation.consensus import beam_consensus
from lidar_wind_toolbox.domain.models import (
    LidarScan,
    RetrievalMethod,
    RetrievalParameters,
    TimeGrid,
    WindRetrievalResult,
)
from lidar_wind_toolbox.retrieval.geometry import build_coordinate_matrix, uvw_2_dir, uvw_2_spd
from lidar_wind_toolbox.signal_calc import estimate_condition_number


def build_time_grid(
    time_values: np.ndarray, date: datetime, minutes: int, offset: int = 0
) -> TimeGrid:
    start = date.replace(tzinfo=timezone.utc) - timedelta(hours=offset)
    step = np.timedelta64(minutes, "m")
    edges = np.arange(
        np.datetime64(start),
        np.datetime64(start + timedelta(days=1) + timedelta(minutes=minutes)),
        step,
    )
    values = np.asarray(time_values).astype("datetime64[ns]")
    sample_bin = np.searchsorted(edges, values, side="right") - 1
    sample_bin[(sample_bin < 0) | (sample_bin >= len(edges) - 1)] = -1
    timestamps = edges[1:].astype("datetime64[s]").astype(np.int64)
    bounds = np.column_stack((edges[:-1], edges[1:])).astype("datetime64[s]").astype(np.int64)
    return TimeGrid(edges, timestamps, bounds, sample_bin)


def retrieve_array(
    scan: LidarScan,
    parameters: RetrievalParameters,
    date: datetime,
    method: RetrievalMethod,
) -> WindRetrievalResult:
    gates = scan.radial_velocity.shape[1]
    grid = build_time_grid(
        scan.time, date, parameters.averaging_minutes, parameters.utc_offset_hours
    )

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

    for time_index in range(result.time.size):
        rays = np.flatnonzero(grid.sample_bin == time_index)
        if not rays.size:
            continue

        consensus_result = beam_consensus(scan, rays, parameters, method)
        if not len(consensus_result.beams):
            continue

        result.record_consensus(time_index, consensus_result)
        valid = np.isfinite(consensus_result.beams)

        geometry = (
            build_coordinate_matrix(consensus_result.beam_azimuth, consensus_result.beam_elevation),
        )

        for gate_index in range(gates):
            good = valid[:, gate_index]
            if good.sum() < max(3, parameters.minimum_radial_velocities):
                continue

            matrix = geometry[good]
            values = consensus_result.beams[good, gate_index]
            consensus_uncertainties = consensus_result.uncertainties[good, gate_index]

            estimate, uncertainties = solve_retrieval(matrix, values, consensus_uncertainties)

            current_r2 = calculate_r2(estimate, matrix, values)
            current_condition_number = estimate_condition_number(matrix)
            current_speed, current_speed_uncertainty = tuple(
                uvw_2_spd(estimate, uncertainties).values()
            )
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

    result.finalize_quality(parameters)
    return result


def solve_retrieval(
    matrix, values, consensus_uncertainties
) -> tuple[Any, ndarray[tuple[Any, ...], dtype[Any]]]:
    estimate, *_ = np.linalg.lstsq(matrix, values, rcond=None)
    pseudoinverse = np.linalg.pinv(matrix)
    covariance = pseudoinverse @ np.diag(np.square(consensus_uncertainties)) @ pseudoinverse.T
    unc = np.sqrt(np.clip(np.diag(covariance), 0, None))
    return estimate, unc


def calculate_r2(estimate, matrix, values) -> float | int | Any:
    predicted = matrix @ estimate
    residual = np.sum((values - predicted) ** 2)
    total = np.sum((values - np.mean(values)) ** 2)
    current_r2 = np.nan if total == 0 else 1 - residual / total
    return current_r2


def calculate_width(elevation_angles: _InexactTimeT, radial_range: ndarray) -> Any:
    return 2 * radial_range * np.cos(np.deg2rad(elevation_angles))


def calculate_height_bounds(elevation_angles: ndarray, range_bounds: ndarray) -> ndarray:
    height_bounds = range_bounds.copy()
    height_bounds *= np.sin(np.deg2rad(elevation_angles))
    return height_bounds


def extract_or_calculate_heights(
    elevation_angles: ndarray, radial_range: ndarray, height_above_instrument: ndarray | None
) -> ndarray:
    heights = height_above_instrument if height_above_instrument is not None else radial_range
    if height_above_instrument is None:
        heights = radial_range * np.sin(np.deg2rad(elevation_angles))
    return heights
