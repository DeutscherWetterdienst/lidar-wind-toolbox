from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from lidar_wind_toolbox.adapter.halo.reader import HaloReaderSettings, read_halo_typed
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


def test_typed_halo_reader_reads_fixture() -> None:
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
    actual = read_halo_typed(content, settings)
    np.testing.assert_allclose(actual.dv.values[0, :3], [-0.2675, -0.4586, -0.8791], atol=1e-5)
    np.testing.assert_array_equal(actual.range.values[:3], [24, 72, 120])


def test_halo_overlapping_gate_index_convention() -> None:
    """Exercise the documented one-sample step using HPL gate indices."""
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
        points_per_gate=16,
    )
    ordinary = read_halo_typed(content, settings)
    overlapping = read_halo_typed(content, replace(settings, overlapping_gates=True))

    np.testing.assert_array_equal(ordinary.range.values[:3], [24, 72, 120])
    np.testing.assert_array_equal(overlapping.range.values[:3], [24, 27, 30])
    ordinary_width = np.diff(ordinary.range_bnds.values[:3], axis=1)
    overlapping_width = np.diff(overlapping.range_bnds.values[:3], axis=1)
    np.testing.assert_allclose(overlapping_width, ordinary_width, rtol=1e-6)
