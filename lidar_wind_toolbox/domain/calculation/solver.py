from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt


def solve_retrieval(
    matrix: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    consensus_uncertainties: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.float64]]:
    estimate, *_ = np.linalg.lstsq(matrix, values, rcond=None)
    pseudoinverse = np.linalg.pinv(matrix)
    covariance = pseudoinverse @ np.diag(np.square(consensus_uncertainties)) @ pseudoinverse.T
    unc = np.sqrt(np.clip(np.diag(covariance), 0, None))
    return estimate, unc


def calculate_r2(
    estimate: npt.NDArray[np.floating[Any]],
    matrix: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
) -> float:
    predicted = matrix @ estimate
    residual = np.sum((values - predicted) ** 2)
    total = np.sum((values - np.mean(values)) ** 2)
    current_r2 = np.nan if total == 0 else 1 - residual / total
    return cast(float, current_r2)
