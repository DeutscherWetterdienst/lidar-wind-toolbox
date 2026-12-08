from datetime import datetime

import numpy as np

from lidar_wind_toolbox.domain.calculation.time_grid import build_time_grid


def test_creation_of_time_grid() -> None:
    timestamps = np.array([1614556831.3416, 1614556836.2016, 1614556840.8996], dtype="float64")
    start_datetime = datetime(2026, 12, 8, 10, 0, 0)
    averaging_minutes = 10

    grid = build_time_grid(timestamps, start_datetime, averaging_minutes)

    assert len(grid.timestamps) == 144
    assert len(grid.edges) == 145
    assert len(grid.sample_bin) == 3
    assert len(grid.bounds) == 144
    assert grid.sample_bin.tolist() == [-1, -1, -1]
