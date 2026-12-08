import numpy as np
import pandas as pd


def get_time_for_dataset(time_series: pd.Series, start_time_iso: str) -> np.ndarray:
    hours = time_series.to_numpy(dtype=np.float64)

    # Unix timestamp at midnight of the start date
    t0 = (
        pd.to_datetime(start_time_iso, format="%Y%m%d %H:%M:%S.%f", utc=True)
        .normalize()
        .timestamp()
    )

    # Detect midnight crossings
    day_offset = np.cumsum(np.diff(hours, prepend=hours[:1]) < -12)

    # Convert decimal hours to Unix timestamps
    time_ds = t0 + hours * 3600 + day_offset * 86400
    return time_ds.astype("datetime64[s]")
