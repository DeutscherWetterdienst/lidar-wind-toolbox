import numpy as np
import pandas as pd

from lidar_wind_toolbox.adapter.halo.streamline_parser import get_time_for_dataset


def test_timestamp_parsing_with_normalizing() -> None:
    time_series = pd.Series([0.008706, 0.010056, 0.011361])

    expected_timestamps = np.array(
        [1614556831.3416, 1614556836.2016, 1614556840.8996], dtype="float64"
    )

    start_time_iso = "20210301 00:04:00.00"
    parsed_time_series = get_time_for_dataset(time_series, start_time_iso)

    assert parsed_time_series[0] == expected_timestamps[0]
    assert parsed_time_series[1] == expected_timestamps[1]
    assert parsed_time_series[2] == expected_timestamps[2]
