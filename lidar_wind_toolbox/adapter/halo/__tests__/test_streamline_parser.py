import pandas as pd

from lidar_wind_toolbox.adapter.halo.streamline_parser import get_time_for_dataset


def test_timestamp_parsing() -> None:

    iso_dates = [
        "2026-12-01T10:30:00Z",
        "2026-12-02T11:45:00Z",
        "2026-12-03T14:15:00Z",
    ]

    dt_index = pd.to_datetime(iso_dates, utc=True)

    time_series = pd.Series([10, 20, 30], index=dt_index)

    start_time_iso = "20210301 00:00:00.00"
    parsed_time_series = get_time_for_dataset(time_series, start_time_iso)
    parsed_time_series
