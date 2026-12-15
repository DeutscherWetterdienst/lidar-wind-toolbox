from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from lidar_wind_toolbox.domain.models import TimeGrid


def build_time_grid(
    time_values: np.ndarray,
    start_datetime: datetime,
    end_datetime: datetime,
    averaging_minutes: int,
    offset: int = 0,
) -> TimeGrid:
    """Build UTC bins for datetime64 samples or numeric Unix seconds.

    Aware bounds are converted to UTC. Naive bounds use UTC unless the legacy
    fixed-hour offset is supplied. Aware bounds cannot also use that offset.
    Bins include their start and exclude their end.
    """
    start_aware = start_datetime.tzinfo is not None and start_datetime.utcoffset() is not None
    end_aware = end_datetime.tzinfo is not None and end_datetime.utcoffset() is not None
    if start_aware != end_aware:
        raise ValueError("start and end must both have timezone information or both be naive")
    if start_aware and offset:
        raise ValueError("offset cannot be combined with timezone-aware bounds")
    if averaging_minutes <= 0:
        raise ValueError("averaging_minutes must be positive")

    if start_aware:
        start = start_datetime.astimezone(timezone.utc).replace(tzinfo=None)
        end = end_datetime.astimezone(timezone.utc).replace(tzinfo=None)
    else:
        start = start_datetime - timedelta(hours=offset)
        end = end_datetime - timedelta(hours=offset)

    duration_seconds = (end - start).total_seconds()
    if duration_seconds <= 0:
        raise ValueError("end_datetime must be after start_datetime")
    if duration_seconds % (averaging_minutes * 60) != 0:
        time_range_minutes = int(duration_seconds // 60)
        raise ValueError(
            f"Start and end rang time ({time_range_minutes}) have to be dividable by the averaging minutes ({averaging_minutes})"
        )

    step = np.timedelta64(averaging_minutes, "m")
    edges = np.arange(
        np.datetime64(start),
        np.datetime64(end) + step,
        step,
    )
    samples = np.asarray(time_values)
    if np.issubdtype(samples.dtype, np.number):
        seconds = samples.astype(np.float64)
        valid = np.isfinite(seconds)
        if np.any(np.abs(seconds[valid]) >= 9_223_372_036):
            raise ValueError("numeric Unix timestamps exceed datetime64[ns] range")
        values = np.full(samples.shape, np.datetime64("NaT"), dtype="datetime64[ns]")
        values[valid] = (
            np.rint(seconds[valid] * 1_000_000_000).astype("int64").astype("datetime64[ns]")
        )
    else:
        values = samples.astype("datetime64[ns]")
    sample_bin = np.searchsorted(edges, values, side="right") - 1
    sample_bin[(sample_bin < 0) | (sample_bin >= len(edges) - 1)] = -1
    timestamps = edges[1:].astype("datetime64[s]").astype(np.int64)
    bounds = np.column_stack((edges[:-1], edges[1:])).astype("datetime64[s]").astype(np.int64)
    return TimeGrid(edges, timestamps, bounds, sample_bin)
