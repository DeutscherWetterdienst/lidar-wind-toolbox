from unittest.mock import patch

import numpy as np
import xarray as xr

from lidar_wind_toolbox.adapter.windcube.reader import read_wcsradial, read_wcsradial_typed
from lidar_wind_toolbox.models import InstrumentMetadata, WindCubeLevel1ReaderSettings


def test_fixed_reader_accepts_typed_settings_and_preserves_legacy_result() -> None:
    root = xr.Dataset(
        {
            "sweep_group_name": ("sweep", ["sweep_1"]),
            "sweep_fixed_angle": ("sweep", [60.0]),
            "time_reference": np.datetime64("2024-07-20T00:00:00"),
        }
    )
    sweep = xr.Dataset(
        {
            "radial_wind_speed": (("time", "range"), [[1.0, 2.0], [2.0, 3.0]]),
            "cnr": (("time", "range"), [[0.0, 0.0], [0.0, 0.0]]),
            "relative_beta": (("time", "range"), np.full((2, 2), 1e-6)),
            "doppler_spectrum_width": (("time", "range"), np.full((2, 2), 0.5)),
            "azimuth": ("time", [0.0, 90.0]),
            "gate_index": ("range", [0, 1]),
            "range_gate_length": 50.0,
        },
        coords={"time": [0.0, 6.0], "range": [25.0, 75.0]},
    )
    cfg = {
        "SYSTEM_LATITUDE": "52",
        "SYSTEM_LONGITUDE": "14",
        "SYSTEM_ALTITUDE": "100",
        "SYSTEM_WAVELENGTH": "1.552e-6",
        "RANGE_GATE_LENGTH": "50",
        "PULS_DURATION": "4e-7",
        "NUMBER_OF_GATE_POINTS": "10",
        "PULSES_PER_DIRECTION": "3000",
        "PULS_REPETITION_FREQ": "10000",
        "FFT_POINTS": "1024",
        "FOCUS": "500",
    }
    instrument = InstrumentMetadata(
        system="windcube",
        instrument_type="test",
        instrument_serial_number="test",
        latitude_deg=52,
        longitude_deg=14,
        altitude_m=100,
        wavelength_m=1.552e-6,
    )
    settings = WindCubeLevel1ReaderSettings(
        pulse_duration_s=4e-7,
        points_per_gate=10,
        pulses_per_direction=3000,
        pulse_repetition_frequency_hz=10000,
        fft_points=1024,
        range_gate_length=50,
        focus_m=500,
    )

    def open_dataset(*args, **kwargs):
        return sweep if kwargs.get("group") else root

    with patch(
        "lidar_wind_toolbox.adapter.windcube.reader.xr.open_dataset", side_effect=open_dataset
    ):
        expected = read_wcsradial(b"synthetic", cfg)
        actual = read_wcsradial_typed(b"synthetic", instrument=instrument, settings=settings)
    assert isinstance(actual, xr.Dataset) and isinstance(expected, xr.Dataset)
    xr.testing.assert_identical(actual, expected)
    np.testing.assert_array_equal(actual.dv, [[1, 2], [2, 3]])
    np.testing.assert_array_equal(actual.zenith, [30, 30])
    np.testing.assert_array_equal(actual.intensity, np.full((2, 2), 2.0))
    assert actual.time.attrs["units"] == "seconds since 2024-07-20 00:00:00"
