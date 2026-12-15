from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from lidar_wind_toolbox.domain.models import TimeGrid
from lidar_wind_toolbox.domain.models.time_values import normalize_time_values
from lidar_wind_toolbox.domain.time import normalize_utc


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
        start = normalize_utc(start_datetime).replace(tzinfo=None)
        end = normalize_utc(end_datetime).replace(tzinfo=None)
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
    values = normalize_time_values(time_values)
    sample_bin = np.searchsorted(edges, values, side="right") - 1
    sample_bin[(sample_bin < 0) | (sample_bin >= len(edges) - 1)] = -1
    seconds = edges.astype("datetime64[ns]").astype(np.int64).astype(np.float64) / 1_000_000_000
    timestamps = seconds[1:]
    bounds = np.column_stack((seconds[:-1], seconds[1:]))
    return TimeGrid(edges, timestamps, bounds, sample_bin)
