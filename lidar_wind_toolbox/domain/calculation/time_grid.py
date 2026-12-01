from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from lidar_wind_toolbox.domain.models import TimeGrid


def build_time_grid(
    time_values: np.ndarray, date: datetime, minutes: int, offset: int = 0
) -> TimeGrid:
    start = date.replace(tzinfo=timezone.utc) - timedelta(hours=offset)
    step = np.timedelta64(minutes, "m")
    edges = np.arange(
        np.datetime64(start),
        np.datetime64(start + timedelta(days=1) + timedelta(minutes=minutes)),
        step,
    )
    values = np.asarray(time_values).astype("datetime64[ns]")
    sample_bin = np.searchsorted(edges, values, side="right") - 1
    sample_bin[(sample_bin < 0) | (sample_bin >= len(edges) - 1)] = -1
    timestamps = edges[1:].astype("datetime64[s]").astype(np.int64)
    bounds = np.column_stack((edges[:-1], edges[1:])).astype("datetime64[s]").astype(np.int64)
    return TimeGrid(edges, timestamps, bounds, sample_bin)
