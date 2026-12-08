from datetime import datetime

import numpy as np
import pytest

from lidar_wind_toolbox.domain.calculation.time_grid import build_time_grid


def test_creation_of_time_grid_for_a_day() -> None:
    timestamps = np.array([1614556831.3416, 1614556836.2016, 1614556840.8996], dtype="float64")
    start_datetime = datetime(2026, 12, 8, 10, 0, 0)
    end_datetime = datetime(2026, 12, 9, 10, 10, 0)
    averaging_minutes = 10

    grid = build_time_grid(timestamps, start_datetime, end_datetime, averaging_minutes)

    assert len(grid.timestamps) == 144
    assert len(grid.edges) == 145
    assert len(grid.sample_bin) == 3
    assert len(grid.bounds) == 144
    assert grid.sample_bin.tolist() == [-1, -1, -1]


def test_creation_of_time_range_has_to_match_averaging_minutes() -> None:
    timestamps = np.array([1614556831.3416, 1614556836.2016, 1614556840.8996], dtype="float64")
    start_datetime = datetime(2026, 12, 8, 10, 0, 0)
    end_datetime = datetime(2026, 12, 8, 10, 12, 0)
    averaging_minutes = 10

    expected_error = (
        "Start and end rang time (12) have to be dividable by the averaging minutes (10)"
    )

    with pytest.raises(ValueError) as value_error:
        build_time_grid(timestamps, start_datetime, end_datetime, averaging_minutes)

    assert value_error.value.args[0] == expected_error


def test_creation_of_time_grid_a_ten_minute_delta() -> None:
    timestamps = np.array([1796720745.0, 1614556836.2016, 1614556840.8996], dtype="float64")
    start_datetime = datetime(2026, 12, 8, 10, 0, 0)
    end_datetime = datetime(2026, 12, 8, 10, 10, 0)
    averaging_minutes = 10

    grid = build_time_grid(timestamps, start_datetime, end_datetime, averaging_minutes)

    assert len(grid.timestamps) == 1
    assert len(grid.edges) == 2
    assert len(grid.sample_bin) == 3
    assert len(grid.bounds) == 1
    assert grid.sample_bin.tolist() == [-1, -1, -1]
