from __future__ import annotations

from typing import Any

import numpy as np
from numpy import dtype, ndarray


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
