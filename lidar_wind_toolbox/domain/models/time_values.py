"""Normalize scan timestamps to timezone-free UTC NumPy datetimes."""

import numpy as np
import numpy.typing as npt


def normalize_time_values(time_values: np.ndarray) -> npt.NDArray[np.datetime64]:
    """Interpret numeric values as Unix seconds and preserve fractional seconds."""
    samples = np.asarray(time_values)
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
    return samples.astype("datetime64[ns]")
