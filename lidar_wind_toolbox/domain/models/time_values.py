"""Normalize scan timestamps to timezone-free UTC NumPy datetimes."""

from datetime import datetime

import numpy as np
import numpy.typing as npt

from lidar_wind_toolbox.domain.time import normalize_utc


def normalize_time_values(time_values: np.ndarray) -> npt.NDArray[np.datetime64]:
    """Interpret numeric values as Unix seconds and preserve fractional seconds."""
    samples = np.asarray(time_values)
    if np.issubdtype(samples.dtype, np.timedelta64) or np.issubdtype(
        samples.dtype, np.complexfloating
    ):
        raise ValueError("timestamps must be datetimes or real Unix seconds")
    if np.issubdtype(samples.dtype, np.number):
        seconds = samples.astype(np.float64)
        valid = np.isfinite(seconds)
        if np.any(np.abs(seconds[valid]) >= 9_223_372_036):
            raise ValueError("numeric Unix timestamps exceed datetime64[ns] range")
        values = np.full(samples.shape, np.datetime64("NaT"), dtype="datetime64[ns]")
        fractional, whole = np.modf(seconds[valid])
        nanoseconds = whole.astype("int64") * 1_000_000_000
        nanoseconds += np.rint(fractional * 1_000_000_000).astype("int64")
        values[valid] = nanoseconds.astype("datetime64[ns]")
        return values
    if samples.dtype.kind == "O":
        values = np.empty(samples.shape, dtype="datetime64[ns]")
        for index, value in np.ndenumerate(samples):
            if value is None or (isinstance(value, datetime) and value != value):
                values[index] = np.datetime64("NaT")
            elif isinstance(value, datetime):
                if value.tzinfo is not None and value.utcoffset() is not None:
                    value = normalize_utc(value).replace(tzinfo=None)
                values[index] = np.datetime64(value.isoformat(), "ns")
            else:
                values[index] = np.datetime64(value, "ns")
        return values
    return samples.astype("datetime64[ns]")
