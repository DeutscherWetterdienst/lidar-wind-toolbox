from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from lidar_wind_toolbox.adapter.halo.reader import HaloReaderSettings, read_halo, read_halo_typed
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


def test_typed_halo_reader_matches_legacy_adapter() -> None:
    data_dir = Path(__file__).parents[2] / "data" / "streamline" / "input"
    content = sorted(data_dir.glob("*.hpl"))[0].read_bytes()
    settings = HaloReaderSettings(
        range_gate_length=48,
        pulse_duration_s=3.84e-7,
        pulses_per_direction=30000,
        pulse_repetition_frequency_hz=10000,
        fft_points=1024,
        latitude_deg=52.209833,
        longitude_deg=14.128655,
        altitude_m=104,
        wavelength_m=1.552e-6,
    )
    config = {
        "RANGE_GATE_LENGTH": "48",
        "PULS_DURATION": "3.84e-7",
        "PULSES_PER_DIRECTION": "30000",
        "PULS_REPETITION_FREQ": "10000",
        "FFT_POINTS": "1024",
        "SYSTEM_LATITUDE": "52.209833",
        "SYSTEM_LONGITUDE": "14.128655",
        "SYSTEM_ALTITUDE": "104",
        "SYSTEM_WAVELENGTH": "1.552e-6",
    }
    xr.testing.assert_identical(read_halo_typed(content, settings), read_halo(content, config))
