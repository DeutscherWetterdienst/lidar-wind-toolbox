"""Instrument adapters must preserve UTC sample times and their fractions."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from lidar_wind_toolbox.domain.calculation.time_grid import build_time_grid
from lidar_wind_toolbox.retrieval.xarray_adapter import halo_scan, windcube_scan


@pytest.mark.parametrize("instrument", ["halo", "windcube"])
@pytest.mark.filterwarnings("error:no explicit representation of timezones:UserWarning")
@pytest.mark.parametrize("time_encoding", ["datetime64", "unix_seconds", "aware_datetime"])
def test_instrument_adapter_preserves_subsecond_utc_time(instrument, time_encoding) -> None:
    time = np.array(["2024-01-01T00:00:00.125", "2024-01-01T00:00:00.875"], dtype="datetime64[ms]")
    if time_encoding == "unix_seconds":
        time = np.array([1704067200.125, 1704067200.875])
    elif time_encoding == "aware_datetime":
        time = pd.DatetimeIndex(["2024-01-01T02:00:00.125+02:00", "2024-01-01T02:00:00.875+02:00"])
    radial = np.array([[1.0], [2.0]])
    if instrument == "halo":
        dataset = xr.Dataset(
            {
                "dv": (("time", "range"), radial),
                "intensity": (("time", "range"), np.full_like(radial, 2.0)),
                "beta": (("time", "range"), np.ones_like(radial)),
                "azi": ("time", [0.0, 90.0]),
                "zenith": ("time", [30.0, 30.0]),
                "range_bnds": (("range", "nv"), [[75.0, 125.0]]),
                "prf": 10000.0,
                "nsmpl": 10.0,
                "nqv": 20.0,
            },
            coords={"time": time, "range": [100.0]},
        )
        scan = halo_scan(dataset, range_gate_length=50)
    else:
        dataset = xr.Dataset(
            {
                "radial_wind_speed": (("time", "gate_index"), radial),
                "cnr": (("time", "gate_index"), np.zeros_like(radial)),
                "azimuth": ("time", [0.0, 90.0]),
                "elevation": ("time", [60.0, 60.0]),
                "range": ("gate_index", [100.0]),
                "range_gate_length": 50.0,
            },
            coords={"time": time},
        )
        scan = windcube_scan(dataset)
    expected = np.array(
        ["2024-01-01T00:00:00.125", "2024-01-01T00:00:00.875"], dtype="datetime64[ns]"
    )
    np.testing.assert_array_equal(scan.time, expected)
    start = datetime(2024, 1, 1, 0, 0, 0, 500000)
    grid = build_time_grid(scan.time, start, start + timedelta(minutes=10), 10)
    np.testing.assert_array_equal(grid.sample_bin, [-1, 0])
    np.testing.assert_array_equal(grid.bounds, [[1704067200.5, 1704067800.5]])
    np.testing.assert_array_equal(grid.timestamps, [1704067800.5])


def test_aware_object_times_preserve_nanoseconds_and_missing_values() -> None:
    from lidar_wind_toolbox.domain.models.time_values import normalize_time_values

    values = np.array(
        [pd.Timestamp("2024-01-01T02:00:00.125000001+02:00"), pd.NaT, None], dtype=object
    )
    actual = normalize_time_values(values)
    np.testing.assert_array_equal(
        actual,
        np.array(["2024-01-01T00:00:00.125000001", "NaT", "NaT"], dtype="datetime64[ns]"),
    )


@pytest.mark.parametrize(
    "values",
    [np.array([1 + 2j]), np.array([1], dtype="timedelta64[s]")],
)
def test_timestamp_normalization_rejects_non_timestamp_units(values) -> None:
    from lidar_wind_toolbox.domain.models.time_values import normalize_time_values

    with pytest.raises(ValueError, match="real Unix seconds"):
        normalize_time_values(values)


def test_timestamp_normalization_rejects_nonexistent_local_sample_time() -> None:
    from zoneinfo import ZoneInfo

    from lidar_wind_toolbox.domain.models.time_values import normalize_time_values

    nonexistent = datetime(2024, 3, 31, 1, 30, tzinfo=ZoneInfo("Europe/London"))
    with pytest.raises(ValueError, match="nonexistent local time"):
        normalize_time_values(np.array([nonexistent], dtype=object))


def test_local_bounds_and_fractional_seconds_survive_netcdf_output(tmp_path) -> None:
    from datetime import timezone

    from lidar_wind_toolbox import write_dataset
    from lidar_wind_toolbox.domain.models import WindRetrievalResult
    from lidar_wind_toolbox.retrieval.xarray_adapter import wind_result_to_xarray

    utc_plus_two = timezone(timedelta(hours=2))
    start = datetime(2024, 1, 1, 0, 0, 0, 500000, tzinfo=utc_plus_two)
    end = start + timedelta(minutes=10)
    sample = np.array(["2023-12-31T22:00:01"], dtype="datetime64[ns]")
    grid = build_time_grid(sample, start, end, 10)
    result = WindRetrievalResult(
        time=grid.timestamps,
        time_bounds=grid.bounds,
        height=np.array([100.0, 200.0]),
        height_bounds=np.array([[75.0, 125.0], [175.0, 225.0]]),
        horizontal_width=np.array([50.0, 100.0]),
    )
    output = tmp_path / "wind.nc"
    write_dataset(wind_result_to_xarray(result), output)

    with xr.open_dataset(output) as reopened:
        np.testing.assert_array_equal(
            reopened.time.values, np.array(["2023-12-31T22:10:00.500"], dtype="datetime64[ns]")
        )
        np.testing.assert_array_equal(
            reopened.time_bnds.values,
            np.array(
                [["2023-12-31T22:00:00.500", "2023-12-31T22:10:00.500"]], dtype="datetime64[ns]"
            ),
        )
