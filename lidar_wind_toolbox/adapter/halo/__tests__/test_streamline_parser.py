import numpy as np
import pandas as pd

from lidar_wind_toolbox.adapter.halo.streamline_parser import get_time_for_dataset


def test_timestamp_parsing() -> None:
    time_series = pd.Series([0.008706, 0.010056, 0.011361])

    dates = np.array(
        ["2021-03-01T00:00:31Z", "2021-03-01T00:00:36Z", "2021-03-01T00:00:40Z"], dtype="datetime64"
    )

    expected_timestamps = dates.astype("datetime64[s]")

    start_time_iso = "20210301 00:00:00.00"
    parsed_time_series = get_time_for_dataset(time_series, start_time_iso)

    assert parsed_time_series[0] == expected_timestamps[0]
    assert parsed_time_series[1] == expected_timestamps[1]
    assert parsed_time_series[2] == expected_timestamps[2]
