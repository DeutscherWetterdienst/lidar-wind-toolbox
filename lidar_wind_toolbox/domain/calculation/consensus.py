from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lidar_wind_toolbox.domain.models import LidarScan, RetrievalMethod, RetrievalParameters
from lidar_wind_toolbox.retrieval.consensus import consensus
from lidar_wind_toolbox.wind_calc import find_num_dir


@dataclass(frozen=True)
class BeamConsensusResult:
    beams: np.ndarray
    uncertainties: np.ndarray
    snr_out: np.ndarray
    beta_out: np.ndarray
    width_out: np.ndarray
    beam_azimuth: np.ndarray
    beam_elevation: np.ndarray


def beam_consensus(
    scan: LidarScan,
    indices: np.ndarray,
    parameters: RetrievalParameters,
    method: RetrievalMethod,
) -> BeamConsensusResult:
    elevation = scan.elevation_angle[indices]
    horizontal = elevation < 89
    vertical = elevation > 89
    azimuth = (scan.azimuth_angle[indices] + parameters.azimuth_offset_degree) % 360
    n_horizontal = parameters.horizontal_directions or (
        parameters.number_of_directions - int(np.any(vertical))
    )
    if n_horizontal < 3 or not np.any(horizontal):
        return empty_consensus(scan)

    horizontal_indices = np.flatnonzero(horizontal)
    local_groups = [np.flatnonzero(np.ones(horizontal_indices.size, dtype=bool))]
    ok, n_horizontal, _, _ = find_num_dir(n_horizontal, local_groups, azimuth[horizontal], 0)
    if not ok:
        return empty_consensus(scan)
    sector_width = 360 / n_horizontal
    phase = float(np.nanmedian(np.mod(azimuth[horizontal], sector_width)))
    centers = (phase + np.arange(n_horizontal) * sector_width) % 360
    excluded = np.asarray(parameters.excluded_azimuths_degree)
    if excluded.size:
        distance = np.abs(((centers[:, None] - excluded[None, :] + 180) % 360) - 180)
        centers = centers[np.all(distance > 1e-9, axis=1)]
    radius = 180 / n_horizontal
    velocity = scan.radial_velocity[indices]
    snr = scan.signal_to_noise_ratio[indices]
    beta = scan.attenuated_backscatter_beta[indices]
    beams: list[np.ndarray] = []
    uncertainties: list[np.ndarray] = []
    snr_out: list[np.ndarray] = []
    beta_out: list[np.ndarray] = []
    width_out: list[np.ndarray] = []
    beam_azimuth: list[float] = []
    beam_elevation: list[float] = []
    for center in centers:
        mask = horizontal & (np.abs(((azimuth - center + 180) % 360) - 180) <= radius)
        if not np.any(mask):
            continue
        values, selected, uncertainty = consensus(
            velocity[mask],
            snr[mask],
            beta[mask],
            parameters.consensus_range_mps,
            parameters.consensus_percentage,
            parameters.snr_threshold_db,
            _velocity_half_range(scan, method),
        )
        beams.append(values)
        uncertainties.append(uncertainty)
        selected_values = np.where(selected, snr[mask], np.nan)
        snr_out.append(np.nanmean(selected_values, axis=0))
        beta_out.append(np.nanmean(np.where(selected, beta[mask], np.nan), axis=0))
        width_out.append(np.nanmean(np.where(selected, _width(scan, mask), np.nan), axis=0))
        beam_azimuth.append(float(center))
        beam_elevation.append(float(np.median(elevation[mask])))
    if np.any(vertical):
        mask = vertical
        values, selected, uncertainty = consensus(
            velocity[mask],
            snr[mask],
            beta[mask],
            parameters.vertical_consensus_range_mps,
            parameters.vertical_consensus_percentage,
            parameters.vertical_snr_threshold_db,
            _velocity_half_range(scan, method),
        )
        beams.append(values)
        uncertainties.append(uncertainty)
        snr_out.append(np.nanmean(np.where(selected, snr[mask], np.nan), axis=0))
        beta_out.append(np.nanmean(np.where(selected, beta[mask], np.nan), axis=0))
        width_out.append(np.nanmean(np.where(selected, _width(scan, mask), np.nan), axis=0))
        beam_azimuth.append(0.0)
        beam_elevation.append(90.0)
    return BeamConsensusResult(
        beams=np.asarray(beams),
        uncertainties=np.asarray(uncertainties),
        snr_out=np.asarray(snr_out),
        beta_out=np.asarray(beta_out),
        width_out=np.asarray(width_out),
        beam_azimuth=np.asarray(beam_azimuth),
        beam_elevation=np.asarray(beam_elevation),
    )


def empty_consensus(scan: LidarScan) -> BeamConsensusResult:
    empty_beam = np.empty((0, scan.radial_velocity.shape[1]))
    return BeamConsensusResult(
        beams=empty_beam,
        uncertainties=empty_beam,
        snr_out=empty_beam,
        beta_out=np.empty(0),
        width_out=np.empty(0),
        beam_azimuth=np.empty(0),
        beam_elevation=np.empty(0),
    )


def _velocity_half_range(scan: LidarScan, method: RetrievalMethod) -> float:
    if method is RetrievalMethod.WINDCUBE_DBS:
        return float((np.nanmax(scan.radial_velocity) - np.nanmin(scan.radial_velocity)) / 2)
    return float(scan.bandwidth or np.nanmax(np.abs(scan.radial_velocity)))


def _width(scan: LidarScan, mask: np.ndarray) -> np.ndarray:
    if scan.spectral_width is None:
        return np.full((int(np.count_nonzero(mask)), scan.radial_velocity.shape[1]), np.nan)
    return scan.spectral_width[mask]
