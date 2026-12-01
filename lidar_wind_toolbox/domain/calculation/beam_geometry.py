from __future__ import annotations

from typing import Any

import numpy as np
from numpy import ndarray
from numpy.lib._function_base_impl import _InexactTimeT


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
