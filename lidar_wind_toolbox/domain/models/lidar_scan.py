"""Normalized NumPy lidar scan model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LidarScan:
    """Normalized observations; ranges and bounds are line-of-sight metres.

    ``height_above_instrument``, when supplied, is vertical metres above the
    instrument. See ``docs/range-contract.md`` for assumptions and open issues.
    """

    time: np.ndarray
    # Coordinates
    azimuth_angle: np.ndarray
    elevation_angle: np.ndarray
    radial_range: np.ndarray
    # Measured values
    radial_velocity: np.ndarray
    signal_to_noise_ratio: np.ndarray
    attenuated_backscatter_beta: np.ndarray
    range_bounds: np.ndarray
    spectral_width: np.ndarray | None = None
    # Scan parameters
    pulse_repetition_frequency: float | None = None
    samples_per_gate: float | None = None
    bandwidth: float | None = None
    gate_length: float | None = None
    # Optional coordinates
    height_above_instrument: np.ndarray | None = None

    def __post_init__(self) -> None:
        ray_count, gate_count = self.radial_velocity.shape
        for name in ("time", "azimuth_angle", "elevation_angle"):
            value = np.asarray(getattr(self, name))
            if value.shape != (ray_count,):
                raise ValueError(f"{name} must have shape ({ray_count},), got {value.shape}")
        for name in ("signal_to_noise_ratio", "attenuated_backscatter_beta"):
            value = np.asarray(getattr(self, name))
            if value.shape != (ray_count, gate_count):
                raise ValueError(f"{name} must match radial_velocity shape")
        if self.radial_range.shape != (gate_count,):
            raise ValueError(f"range must have one value per gate, found {self.radial_range.shape}")
        if self.range_bounds.shape != (gate_count, 2):
            raise ValueError(
                f"range_bounds must have shape ({gate_count}, 2), found {self.range_bounds.shape}"
            )
        if self.spectral_width is not None and self.spectral_width.shape != (ray_count, gate_count):
            raise ValueError("spectral_width must match radial_velocity shape")
