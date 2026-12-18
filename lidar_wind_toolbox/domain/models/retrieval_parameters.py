"""Typed retrieval configuration model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalParameters:
    # scan parameter
    number_of_directions: int
    # processing parameter
    averaging_minutes: int
    consensus_range_mps: float
    consensus_percentage: float
    snr_threshold_db: float
    # quality control
    minimum_radial_velocities: int
    condition_number_threshold: float
    r2_threshold: float
    # processing options
    blindzone_gates: int = 0
    azimuth_offset_degree: float = 0.0
    excluded_azimuths_degree: tuple[float, ...] = ()
    horizontal_directions: int | None = None
    vertical_consensus_range_mps: float = 2.0
    vertical_consensus_percentage: float = 30.0
    vertical_snr_threshold_db: float = 0.0
    utc_offset_hours: int = 0
