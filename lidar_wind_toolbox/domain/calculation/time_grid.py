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
    time_range_minutes = int((end_datetime - start_datetime).total_seconds() // 60)
    if time_range_minutes % averaging_minutes != 0:
        raise ValueError(
            f"Start and end rang time ({time_range_minutes}) have to be dividable by the averaging minutes ({averaging_minutes})"
        )

    start = start_datetime.replace(tzinfo=timezone.utc) - timedelta(hours=offset)
    end = end_datetime.replace(tzinfo=timezone.utc) - timedelta(hours=offset)

    step = np.timedelta64(averaging_minutes, "m")
    edges = np.arange(
        np.datetime64(start),
        np.datetime64(end) + step,
        step,
    )
    values = np.asarray(time_values).astype("datetime64[ns]")
    sample_bin = np.searchsorted(edges, values, side="right") - 1
    sample_bin[(sample_bin < 0) | (sample_bin >= len(edges) - 1)] = -1
    timestamps = edges[1:].astype("datetime64[s]").astype(np.int64)
    bounds = np.column_stack((edges[:-1], edges[1:])).astype("datetime64[s]").astype(np.int64)
    return TimeGrid(edges, timestamps, bounds, sample_bin)
