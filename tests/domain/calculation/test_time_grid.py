from datetime import datetime

import numpy as np
import pytest

from lidar_wind_toolbox.domain.calculation.time_grid import build_time_grid


def test_creation_of_time_grid_for_a_day() -> None:
    timestamps = np.array([1614556831.3416, 1614556836.2016, 1614556840.8996], dtype="float64")
    start_datetime = datetime(2026, 12, 8, 10, 0, 0)
    end_datetime = datetime(2026, 12, 9, 10, 0, 0)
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


def test_samples_at_bin_edges_are_start_inclusive_and_end_exclusive() -> None:
    values = np.array(
        [
            "2023-12-31T23:59:59.999",
            "2024-01-01T00:00:00.000",
            "2024-01-01T00:09:59.999",
            "2024-01-01T00:10:00.000",
            "2024-01-01T00:19:59.999",
            "2024-01-01T00:20:00.000",
        ],
        dtype="datetime64[ms]",
    )
    grid = build_time_grid(values, datetime(2024, 1, 1), datetime(2024, 1, 1, 0, 20), 10)

    np.testing.assert_array_equal(grid.sample_bin, [-1, 0, 0, 1, 1, -1])
    edges = np.array(
        ["2024-01-01T00:00", "2024-01-01T00:10", "2024-01-01T00:20"],
        dtype="datetime64[s]",
    ).astype(np.int64)
    np.testing.assert_array_equal(grid.timestamps, edges[1:])
    np.testing.assert_array_equal(grid.bounds, [[edges[0], edges[1]], [edges[1], edges[2]]])


def test_offset_shifts_bin_edges_across_midnight() -> None:
    # Current offset convention: local midnight at UTC+2 corresponds to 22:00 UTC.
    samples = np.array(["2023-12-31T21:59:59", "2023-12-31T22:00:00"], dtype="datetime64[s]")
    grid = build_time_grid(samples, datetime(2024, 1, 1), datetime(2024, 1, 1, 0, 10), 10, offset=2)

    np.testing.assert_array_equal(grid.sample_bin, [-1, 0])
    np.testing.assert_array_equal(
        grid.edges.astype("datetime64[s]"),
        np.array(["2023-12-31T22:00:00", "2023-12-31T22:10:00"], dtype="datetime64[s]"),
    )
