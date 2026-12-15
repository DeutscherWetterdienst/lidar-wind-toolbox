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


def test_timezone_aware_bounds_are_converted_to_utc() -> None:
    from datetime import timedelta, timezone

    berlin_offset = timezone(timedelta(hours=2))
    samples = np.array(["2023-12-31T22:00:00", "2023-12-31T22:09:59"], dtype="datetime64[s]")
    grid = build_time_grid(
        samples,
        datetime(2024, 1, 1, 0, 0, tzinfo=berlin_offset),
        datetime(2024, 1, 1, 0, 10, tzinfo=berlin_offset),
        10,
    )
    np.testing.assert_array_equal(grid.sample_bin, [0, 0])
    np.testing.assert_array_equal(
        grid.edges.astype("datetime64[s]"),
        np.array(["2023-12-31T22:00:00", "2023-12-31T22:10:00"], dtype="datetime64[s]"),
    )


def test_dst_fallback_uses_elapsed_utc_time() -> None:
    from zoneinfo import ZoneInfo

    london = ZoneInfo("Europe/London")
    start = datetime(2024, 10, 27, 1, 30, tzinfo=london, fold=0)
    end = datetime(2024, 10, 27, 1, 30, tzinfo=london, fold=1)
    samples = np.array(["2024-10-27T00:30:00", "2024-10-27T01:15:00"], dtype="datetime64[s]")
    grid = build_time_grid(samples, start, end, 30)

    np.testing.assert_array_equal(grid.sample_bin, [0, 1])
    np.testing.assert_array_equal(
        grid.edges.astype("datetime64[s]"),
        np.array(
            ["2024-10-27T00:30", "2024-10-27T01:00", "2024-10-27T01:30"], dtype="datetime64[s]"
        ),
    )


def test_dst_spring_forward_uses_elapsed_utc_time() -> None:
    from zoneinfo import ZoneInfo

    london = ZoneInfo("Europe/London")
    start = datetime(2024, 3, 31, 0, 30, tzinfo=london)
    end = datetime(2024, 3, 31, 2, 30, tzinfo=london)
    samples = np.array(["2024-03-31T00:30", "2024-03-31T01:15"], dtype="datetime64[s]")
    grid = build_time_grid(samples, start, end, 30)

    np.testing.assert_array_equal(grid.sample_bin, [0, 1])
    np.testing.assert_array_equal(
        grid.edges.astype("datetime64[s]"),
        np.array(
            ["2024-03-31T00:30", "2024-03-31T01:00", "2024-03-31T01:30"], dtype="datetime64[s]"
        ),
    )


def test_time_grid_rejects_nonexistent_local_time() -> None:
    from zoneinfo import ZoneInfo

    london = ZoneInfo("Europe/London")
    with pytest.raises(ValueError, match="nonexistent local time"):
        build_time_grid(
            np.array([], dtype="datetime64[s]"),
            datetime(2024, 3, 31, 1, 30, tzinfo=london),
            datetime(2024, 3, 31, 3, 0, tzinfo=london),
            30,
        )


def test_aware_bounds_cannot_also_apply_legacy_offset() -> None:
    from datetime import timezone

    with pytest.raises(ValueError, match="offset.*timezone-aware"):
        build_time_grid(
            np.array([], dtype="datetime64[s]"),
            datetime(2024, 1, 1, tzinfo=timezone.utc),
            datetime(2024, 1, 1, 0, 10, tzinfo=timezone.utc),
            10,
            offset=2,
        )


def test_time_grid_rejects_mixed_naive_and_aware_bounds() -> None:
    from datetime import timezone

    with pytest.raises(ValueError, match="both.*timezone"):
        build_time_grid(
            np.array([], dtype="datetime64[s]"),
            datetime(2024, 1, 1),
            datetime(2024, 1, 1, 0, 10, tzinfo=timezone.utc),
            10,
        )


def test_float_unix_timestamps_are_seconds_including_fractions() -> None:
    samples = np.array([1704067199.9, 1704067200.0, 1704067799.9, 1704067800.0, np.nan])
    grid = build_time_grid(samples, datetime(2024, 1, 1), datetime(2024, 1, 1, 0, 10), 10)
    np.testing.assert_array_equal(grid.sample_bin, [-1, 0, 0, -1, -1])


@pytest.mark.parametrize(
    ("start", "end", "averaging_minutes"),
    [
        (datetime(2024, 1, 1), datetime(2024, 1, 1), 10),
        (datetime(2024, 1, 1, 0, 10), datetime(2024, 1, 1), 10),
        (datetime(2024, 1, 1), datetime(2024, 1, 1, 0, 10), 0),
        (datetime(2024, 1, 1), datetime(2024, 1, 1, 0, 10, 1), 10),
    ],
)
def test_time_grid_rejects_invalid_windows(start, end, averaging_minutes) -> None:
    with pytest.raises(ValueError):
        build_time_grid(np.array([], dtype="datetime64[s]"), start, end, averaging_minutes)
