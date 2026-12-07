from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BeamConsensusResult:
    beams: np.ndarray
    uncertainties: np.ndarray
    snr_out: np.ndarray
    beta_out: np.ndarray
    width_out: np.ndarray
    beam_azimuth: np.ndarray
    beam_elevation: np.ndarray
