"""Regression checks for experimental stare processing and quicklooks.

These tests use small, synthetic Level-2 grids; they are not scientific validation.
"""

from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from lidar_wind_toolbox.config import config
from lidar_wind_toolbox.stare.processing import (
    build_stare_l1_filename,
    build_stare_l2_filename,
    build_wind_l2_filename,
)
from lidar_wind_toolbox.stare.quicklooks import write_stare_l2_quicklooks

DATE = datetime(2024, 7, 20)
EXAMPLE_CONF = Path(__file__).resolve().parents[1] / "examples" / "stare_awi_288.conf"


def test_stare_legacy_imports_remain_compatible():
    import importlib

    for old, new in (
        ("stare_calc", "calculation"),
        ("stare_proc", "processing"),
        ("stare_ql", "quicklooks"),
    ):
        assert importlib.import_module(f"lidar_wind_toolbox.{old}") is importlib.import_module(
            f"lidar_wind_toolbox.stare.{new}"
        )


def test_example_config_is_parseable_and_uses_awi_288():
    cfg = config.gen_confDict(url=str(EXAMPLE_CONF))
    assert cfg["NC_STARE_L1_BASENAME"] == "awi_rao_dlidST00_l1_any_v04_"
    assert cfg["STARE_AVG_MIN"] == "30"
    assert cfg["NC_STARE_L2_QL_BASENAME"] == "awi_rao_dlidST00_l2_stare_ql_"


def test_daily_filename_builders_do_not_create_input_directories(tmp_path):
    cfg = {
        "NC_STARE_L1_PATH": str(tmp_path / "stare_input"),
        "NC_STARE_L1_BASENAME": "stare_",
        "NC_WIND_L2_PATH": str(tmp_path / "wind_input"),
        "NC_WIND_L2_BASENAME": "wind_",
        "NC_STARE_L2_PATH": str(tmp_path / "output"),
        "NC_STARE_L2_BASENAME": "l2_",
    }
    assert build_stare_l1_filename(cfg, DATE).endswith("stare_20240720.nc")
    assert build_wind_l2_filename(cfg, DATE).endswith("wind_20240720.nc")
    assert not (tmp_path / "stare_input").exists()
    assert not (tmp_path / "wind_input").exists()
    assert build_stare_l2_filename(cfg, DATE, create_dir=False).endswith("l2_20240720.nc")
    assert not (tmp_path / "output").exists()
    build_stare_l2_filename(cfg, DATE)
    assert (tmp_path / "output" / "2024" / "202407").is_dir()


@pytest.fixture
def synthetic_stare_l2(tmp_path):
    times = pd.date_range("2024-07-20 00:15", periods=4, freq="30min")
    heights = [48.0, 96.0, 144.0, 192.0]
    shape = (len(times), len(heights))
    ds = xr.Dataset(
        {
            "epsilon": (("time", "height"), np.full(shape, 1e-4, dtype="f4")),
            "atmospheric_variance": (("time", "height"), np.full(shape, 0.04, dtype="f4")),
            "w_mean": (
                ("time", "height"),
                np.linspace(-0.2, 0.2, np.prod(shape)).reshape(shape).astype("f4"),
            ),
        },
        coords={"time": times, "height": heights},
    )
    l2_file = tmp_path / "input_stare_l2.nc"
    ds.to_netcdf(l2_file, engine="scipy")
    return l2_file


def test_stare_quicklooks_use_configured_basename(tmp_path, synthetic_stare_l2):
    cfg = {
        "NC_STARE_L2_QL_PATH": str(tmp_path / "ql"),
        "NC_STARE_L2_QL_BASENAME": "stare_preview_",
        "STARE_QL_MAX_HEIGHT": "3000",
    }
    output = write_stare_l2_quicklooks(synthetic_stare_l2, DATE, cfg)
    assert set(output) == {"epsilon", "atmospheric_variance", "wmean"}
    for name, filename in output.items():
        assert filename is not None
        assert Path(filename).is_file()
        assert Path(filename).stat().st_size > 1000
        assert Path(filename).name.startswith("stare_preview_")
        assert filename.endswith("20240720.png")


def test_quicklooks_missing_l2_does_not_create_output_dir(tmp_path):
    cfg = {"NC_STARE_L2_QL_PATH": str(tmp_path / "output")}
    with pytest.raises(FileNotFoundError):
        write_stare_l2_quicklooks(tmp_path / "missing.nc", DATE, cfg)
    assert not (tmp_path / "output").exists()


def test_typed_stare_quicklooks_use_explicit_paths(tmp_path, synthetic_stare_l2):
    from lidar_wind_toolbox.stare import StareQuicklookSettings, write_stare_quicklooks

    paths = {
        "epsilon": tmp_path / "figures" / "epsilon.png",
        "atmospheric_variance": tmp_path / "figures" / "variance.png",
        "wmean": tmp_path / "figures" / "wmean.png",
    }
    result = write_stare_quicklooks(
        synthetic_stare_l2,
        DATE.replace(tzinfo=UTC),
        epsilon_path=paths["epsilon"],
        variance_path=paths["atmospheric_variance"],
        wmean_path=paths["wmean"],
        settings=StareQuicklookSettings(max_height_m=3000),
    )
    assert result == paths
    assert all(path.stat().st_size > 1000 for path in paths.values())


def test_quicklook_prefix_fallback_preserves_legacy_naming(tmp_path):
    from lidar_wind_toolbox.stare.quicklooks import build_stare_ql_filename

    cfg = {
        "NC_STARE_L2_QL_PATH": str(tmp_path / "ql"),
        "NC_STARE_L2_BASENAME": "stare_",
    }
    assert (
        Path(build_stare_ql_filename(cfg, DATE, "epsilon")).name == "stare_epsilon_ql_20240720.png"
    )


def test_wind_smoothing_provenance_flags_and_uncertainty():
    """Missing raw samples filled by rolling windows must not be marked missing."""
    import numpy as np
    import pandas as pd
    import xarray as xr

    from lidar_wind_toolbox.stare.calculation import (
        build_u_for_epsilon_xr,
        estimate_u_uncertainty_from_fill_flag,
    )

    winds = xr.DataArray(
        np.array([[4.0, np.nan], [np.nan, np.nan], [5.0, 6.0]]),
        dims=("time", "height"),
        coords={
            "time": pd.date_range("2024-07-20", periods=3, freq="30min"),
            "height": [100.0, 200.0],
        },
    )
    u, flags = build_u_for_epsilon_xr(
        winds,
        time_smooth=3,
        height_smooth=2,
        min_u=0.1,
    )
    assert bool(u.notnull().all())
    assert not bool(((flags == 5) & u.notnull()).any())
    assert int(flags.sel(time="2024-07-20T00:30:00", height=100)) == 2
    assert int(flags.sel(time="2024-07-20T00:00:00", height=200)) == 3
    uncertainty = estimate_u_uncertainty_from_fill_flag(u, flags)
    assert bool(uncertainty.notnull().all())


def test_wind_no_smoothing_retains_original_flag():
    import numpy as np
    import pandas as pd
    import xarray as xr

    from lidar_wind_toolbox.stare.calculation import build_u_for_epsilon_xr

    winds = xr.DataArray(
        np.array([[4.0, np.nan], [5.0, np.nan]]),
        dims=("time", "height"),
        coords={
            "time": pd.date_range("2024-07-20", periods=2, freq="30min"),
            "height": [100.0, 200.0],
        },
    )
    _, flags = build_u_for_epsilon_xr(
        winds,
        time_smooth=1,
        height_smooth=1,
        interp_time=False,
        interp_height=False,
        nearest_fallback=False,
    )
    assert (flags.sel(height=100.0) == 0).all().item()
    assert (flags.sel(height=200.0) == 5).all().item()


@pytest.fixture
def synthetic_stare_inputs():
    rng = np.random.default_rng(34)
    times = pd.date_range("2024-07-20", periods=201, freq="6s")
    heights = np.arange(1, 9) * 50.0
    shape = (len(times), len(heights))
    velocity = rng.normal(0, 0.5, shape).cumsum(axis=0) * 0.1
    stare = xr.Dataset(
        {
            "dv": (("time", "range"), velocity),
            "intensity": (("time", "range"), 1.1 + rng.uniform(0, 0.01, shape)),
        },
        coords={"time": times, "range": heights},
    )
    wind = xr.Dataset(
        {"wspeed": (("time", "height"), np.full((4, len(heights)), 5.0))},
        coords={
            "time": pd.date_range("2024-07-19 23:50", periods=4, freq="10min"),
            "height": heights,
        },
    )
    return stare, wind


def test_stare_file_runner_uses_explicit_paths_and_settings(tmp_path, synthetic_stare_inputs):
    from datetime import timedelta

    from lidar_wind_toolbox.stare import (
        StareRetrievalSettings,
        retrieve_stare_epsilon,
        run_stare_files,
    )

    stare, wind = synthetic_stare_inputs
    stare_path = tmp_path / "stare.nc"
    wind_path = tmp_path / "wind.nc"
    output_path = tmp_path / "products" / "epsilon.nc"
    stare.to_netcdf(stare_path)
    wind.to_netcdf(wind_path)
    settings = StareRetrievalSettings(
        snr_limit=0, n_negatives=100, u_time_smooth=1, u_height_smooth=1, min_sigma2=0
    )
    start = DATE.replace(tzinfo=UTC)
    end = start + timedelta(minutes=20)
    expected = retrieve_stare_epsilon(stare, wind, settings=settings, start=start, end=end)

    assert (
        run_stare_files(stare_path, wind_path, output_path, settings=settings, start=start, end=end)
        == output_path
    )
    with xr.open_dataset(output_path, decode_times=False) as actual:
        np.testing.assert_allclose(actual.epsilon, expected.epsilon, equal_nan=True)
        np.testing.assert_array_equal(actual.time, expected.time)
        np.testing.assert_array_equal(actual.time_bnds, expected.time_bnds)
        assert "config" not in actual
    with pytest.raises(FileExistsError):
        run_stare_files(stare_path, wind_path, output_path, settings=settings, overwrite=False)


def test_stare_epsilon_calculation_and_netcdf_roundtrip(tmp_path, synthetic_stare_inputs):
    """Preserve the experimental numerical result across structural changes."""
    from lidar_wind_toolbox.stare.processing import lvl2_stare_epsilon, stare_output_to_xarray

    stare, wind = synthetic_stare_inputs
    times = pd.DatetimeIndex(stare.time.values)
    internal = lvl2_stare_epsilon(
        stare,
        wind,
        date_start=times[0],
        date_end=times[-1],
        binsize="10min",
        snr_limit=0,
        n_negatives=100,
        u_time_smooth=1,
        u_height_smooth=1,
        min_sigma2=0,
    )
    assert internal.sizes == {"time": 2, "height": 8, "nv": 2}
    np.testing.assert_array_equal(
        internal.time.values.astype("datetime64[s]"),
        np.array(["2024-07-20T00:10", "2024-07-20T00:20"], dtype="datetime64[s]"),
    )
    np.testing.assert_array_equal(internal.n_samples.values[:, 0], [100, 100])
    np.testing.assert_allclose(
        internal.epsilon.values[0, :3], [6.66358583e-5, 2.11896755e-4, 1.02167530e-5], rtol=1e-5
    )
    output = stare_output_to_xarray(internal)
    target = tmp_path / "stare.nc"
    output.to_netcdf(target, encoding={name: {"zlib": True} for name in output.data_vars})
    with xr.open_dataset(target) as reopened:
        np.testing.assert_allclose(reopened.epsilon, internal.epsilon, rtol=1e-6)
        np.testing.assert_array_equal(reopened.qepsilon, internal.qepsilon)
        np.testing.assert_array_equal(
            reopened.time.values.astype("datetime64[s]"),
            np.array(["2024-07-20T00:10", "2024-07-20T00:20"], dtype="datetime64[s]"),
        )
        np.testing.assert_array_equal(
            reopened.time_bnds.values.astype("datetime64[s]"),
            np.array(
                [
                    ["2024-07-20T00:00", "2024-07-20T00:10"],
                    ["2024-07-20T00:10", "2024-07-20T00:20"],
                ],
                dtype="datetime64[s]",
            ),
        )


def test_legacy_stare_processing_produces_expected_values(synthetic_stare_inputs):
    from lidar_wind_toolbox.stare.processing import process_stare_l2_from_ds

    stare, wind = synthetic_stare_inputs
    config = {
        "STARE_AVG_MIN": "10",
        "STARE_SNR_LIMIT": "0",
        "STARE_N_NEGATIVES": "100",
        "STARE_U_TIME_SMOOTH": "1",
        "STARE_U_HEIGHT_SMOOTH": "1",
        "STARE_MIN_SIGMA2": "0",
        "STARE_ADD_EPSILON_UNCERTAINTY": "1",
    }
    result = process_stare_l2_from_ds(stare, wind, DATE, config)
    assert result.sizes == {"time": 144, "height": 8, "nv": 2}
    np.testing.assert_allclose(
        result.epsilon.values[0, :3], [6.66358583e-5, 2.11896755e-4, 1.02167530e-5], rtol=1e-5
    )
    assert "epsilon_uncertainty" in result
    assert "STARE_ADD_EPSILON_UNCERTAINTY=1" in result.config.item()


@pytest.mark.parametrize("uncertainty", [False, True])
def test_typed_stare_api_matches_legacy_processing(synthetic_stare_inputs, uncertainty):
    from datetime import timedelta

    from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon
    from lidar_wind_toolbox.stare.processing import process_stare_l2_from_ds

    stare, wind = synthetic_stare_inputs
    config = {
        "STARE_AVG_MIN": "10",
        "STARE_SNR_LIMIT": "0",
        "STARE_N_NEGATIVES": "100",
        "STARE_U_TIME_SMOOTH": "1",
        "STARE_U_HEIGHT_SMOOTH": "1",
        "STARE_MIN_SIGMA2": "0",
        "STARE_ADD_EPSILON_UNCERTAINTY": str(int(uncertainty)),
    }
    settings = StareRetrievalSettings(
        snr_limit=0,
        n_negatives=100,
        u_time_smooth=1,
        u_height_smooth=1,
        min_sigma2=0,
        add_epsilon_uncertainty=uncertainty,
    )
    expected = process_stare_l2_from_ds(stare, wind, DATE, config).drop_vars("config")
    actual = retrieve_stare_epsilon(
        stare,
        wind,
        settings=settings,
        start=DATE.replace(tzinfo=UTC),
        end=(DATE + timedelta(days=1)).replace(tzinfo=UTC),
    )
    xr.testing.assert_identical(actual, expected)
    assert np.isfinite(actual.epsilon.values[:2]).all()
    assert ("epsilon_uncertainty" in actual) is uncertainty
    assert "config" not in actual


def test_legacy_stare_settings_are_parsed_at_boundary(monkeypatch):
    from lidar_wind_toolbox.stare import StareRetrievalSettings
    from lidar_wind_toolbox.stare.processing import process_stare_l2_from_ds

    captured = {}
    internal = xr.Dataset()

    def fake_retrieve(stare, wind, *, settings, start, end):
        captured.update(settings=settings, start=start, end=end)
        return internal

    monkeypatch.setattr("lidar_wind_toolbox.stare.api._retrieve_stare_internal", fake_retrieve)
    monkeypatch.setattr(
        "lidar_wind_toolbox.stare.processing.stare_output_to_xarray", lambda ds, confDict: ds
    )
    config = {
        "AVG_MIN": "15",
        "STARE_ELEVATION_DEG": "80",
        "STARE_DV_NAME": "velocity",
        "STARE_INTENSITY_NAME": "signal",
        "STARE_RANGE_NAME": "distance",
        "STARE_TIME_NAME": "timestamp",
        "STARE_WIND_NAME": "wind",
        "STARE_SNR_LIMIT": "2",
        "STARE_N_NEGATIVES": "7",
        "STARE_NOISE_MIN": "0.0001",
        "STARE_NOISE_SMOOTH_MIN": "0.0002",
        "STARE_U_MIN": "0.5",
        "STARE_U_TIME_SMOOTH": "3",
        "STARE_U_HEIGHT_SMOOTH": "2",
        "STARE_U_USE_MEDIAN": "no",
        "STARE_LAGS": "0,1,2,3,4,5",
        "STARE_FIT_LAGS": "2,5",
        "STARE_SAMPLE_SPACING_SECONDS": "4",
        "STARE_BEAM_DIVERGENCE_RAD": "0.02",
        "STARE_MIN_SIGMA2": "0.001",
        "STARE_ADD_EPSILON_UNCERTAINTY": "yes",
        "STARE_EPSILON_MIN_SAMPLES": "4",
    }
    assert process_stare_l2_from_ds(xr.Dataset(), xr.Dataset(), DATE, config) is internal
    assert captured["settings"] == StareRetrievalSettings(
        averaging_minutes=15,
        dv_name="velocity",
        intensity_name="signal",
        range_name="distance",
        time_name="timestamp",
        wind_name="wind",
        stare_elevation_deg=80,
        wind_support_elevation_deg=80,
        snr_limit=2,
        n_negatives=7,
        noise_min=0.0001,
        noise_smooth_min=0.0002,
        u_min=0.5,
        u_time_smooth=3,
        u_height_smooth=2,
        u_use_median=False,
        lags=(0, 1, 2, 3, 4, 5),
        fit_lags=(2, 5),
        sample_spacing_seconds=4,
        beam_divergence_half_angle_rad=0.02,
        min_sigma2=0.001,
        add_epsilon_uncertainty=True,
        epsilon_min_samples=4,
    )
    assert captured["start"] == pd.Timestamp("2024-07-20")
    assert captured["end"] == pd.Timestamp("2024-07-21")
    config.update(STARE_AVG_MIN="30", WIND_SUPPORT_ELEVATION_DEG="60")
    process_stare_l2_from_ds(xr.Dataset(), xr.Dataset(), DATE, config)
    assert captured["settings"].averaging_minutes == 30
    assert captured["settings"].wind_support_elevation_deg == 60


def test_typed_stare_api_infers_daily_bounds(synthetic_stare_inputs):
    from datetime import timedelta

    from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon

    stare, wind = synthetic_stare_inputs
    settings = StareRetrievalSettings(
        snr_limit=0, n_negatives=100, u_time_smooth=1, u_height_smooth=1, min_sigma2=0
    )
    inferred = retrieve_stare_epsilon(stare, wind, settings=settings)
    explicit = retrieve_stare_epsilon(
        stare,
        wind,
        settings=settings,
        start=DATE.replace(tzinfo=UTC),
        end=(DATE + timedelta(days=1)).replace(tzinfo=UTC),
    )
    xr.testing.assert_identical(inferred, explicit)


def test_daily_stare_runner_works_without_client(tmp_path, synthetic_stare_inputs):
    from lidar_wind_toolbox.stare.processing import run_stare_l2_daily

    stare, wind = synthetic_stare_inputs
    config = {
        "NC_STARE_L1_PATH": str(tmp_path / "stare"),
        "NC_STARE_L1_BASENAME": "stare_",
        "NC_WIND_L2_PATH": str(tmp_path / "wind"),
        "NC_WIND_L2_BASENAME": "wind_",
        "NC_STARE_L2_PATH": str(tmp_path / "output"),
        "NC_STARE_L2_BASENAME": "l2_",
        "STARE_AVG_MIN": "10",
        "STARE_SNR_LIMIT": "0",
        "STARE_N_NEGATIVES": "100",
        "STARE_U_TIME_SMOOTH": "1",
        "STARE_U_HEIGHT_SMOOTH": "1",
        "STARE_MIN_SIGMA2": "0",
    }
    stare_file = Path(build_stare_l1_filename(config, DATE))
    wind_file = Path(build_wind_l2_filename(config, DATE))
    stare_file.parent.mkdir(parents=True)
    wind_file.parent.mkdir(parents=True)
    stare.to_netcdf(stare_file)
    wind.to_netcdf(wind_file)

    output_path = Path(run_stare_l2_daily(DATE, config))
    with xr.open_dataset(output_path) as result:
        assert result.sizes == {"time": 144, "height": 8, "nv": 2}
        np.testing.assert_allclose(
            result.epsilon.values[0, :3],
            [6.66358583e-5, 2.11896755e-4, 1.02167530e-5],
            rtol=1e-5,
        )
        assert "config" in result


@pytest.mark.parametrize("encoding", ["aware", "unix_seconds"])
def test_typed_stare_normalizes_input_times_and_bounds(synthetic_stare_inputs, encoding):
    from datetime import timedelta, timezone

    from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon

    stare, wind = synthetic_stare_inputs
    settings = StareRetrievalSettings(
        snr_limit=0, n_negatives=100, u_time_smooth=1, u_height_smooth=1, min_sigma2=0
    )
    start = datetime(2024, 7, 20, tzinfo=UTC)
    end = start + timedelta(minutes=20)
    expected = retrieve_stare_epsilon(stare, wind, settings=settings, start=start, end=end)

    def change_time(dataset):
        times = pd.DatetimeIndex(dataset.time.values).tz_localize("UTC")
        values = (
            times.tz_convert("Europe/Berlin")
            if encoding == "aware"
            else times.as_unit("ns").asi8 / 1e9
        )
        return dataset.assign_coords(time=values)

    local_stare, local_wind = change_time(stare), change_time(wind)
    original_stare, original_wind = local_stare.copy(deep=True), local_wind.copy(deep=True)
    local = timezone(timedelta(hours=2))
    actual = retrieve_stare_epsilon(
        local_stare,
        local_wind,
        settings=settings,
        start=start.astimezone(local),
        end=end.astimezone(local),
    )
    xr.testing.assert_identical(actual, expected)
    xr.testing.assert_identical(local_stare, original_stare)
    xr.testing.assert_identical(local_wind, original_wind)


def test_typed_stare_rejects_naive_and_nonexistent_bounds(synthetic_stare_inputs):
    from zoneinfo import ZoneInfo

    from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon

    stare, wind = synthetic_stare_inputs
    with pytest.raises(ValueError, match="timezone-aware"):
        retrieve_stare_epsilon(stare, wind, settings=StareRetrievalSettings(), start=DATE)
    with pytest.raises(ValueError, match="nonexistent local time"):
        retrieve_stare_epsilon(
            stare,
            wind,
            settings=StareRetrievalSettings(),
            start=datetime(2024, 3, 31, 1, 30, tzinfo=ZoneInfo("Europe/London")),
        )


def test_stare_daily_paths_and_window_use_the_same_utc_day(tmp_path):
    from datetime import timedelta, timezone

    from lidar_wind_toolbox.stare.processing import _get_daily_timerange
    from lidar_wind_toolbox.stare.quicklooks import build_stare_ql_filename

    local_day = datetime(2024, 7, 21, 0, 30, tzinfo=timezone(timedelta(hours=2)))
    config = {
        "NC_STARE_L1_PATH": str(tmp_path / "l1"),
        "NC_STARE_L1_BASENAME": "stare_",
        "NC_WIND_L2_PATH": str(tmp_path / "wind"),
        "NC_WIND_L2_BASENAME": "wind_",
        "NC_STARE_L2_PATH": str(tmp_path / "l2"),
        "NC_STARE_L2_BASENAME": "l2_",
        "NC_STARE_L2_QL_PATH": str(tmp_path / "ql"),
        "NC_STARE_L2_QL_BASENAME": "ql_",
    }
    assert build_stare_l1_filename(config, local_day).endswith("2024/202407/stare_20240720.nc")
    assert build_wind_l2_filename(config, local_day).endswith("2024/202407/wind_20240720.nc")
    assert build_stare_l2_filename(config, local_day, create_dir=False).endswith(
        "2024/202407/l2_20240720.nc"
    )
    assert build_stare_ql_filename(config, local_day, "epsilon").endswith(
        "2024/202407/ql_epsilon_20240720.png"
    )
    assert _get_daily_timerange(local_day) == (
        pd.Timestamp("2024-07-20"),
        pd.Timestamp("2024-07-21"),
    )


def test_typed_stare_rejects_input_without_valid_times(synthetic_stare_inputs):
    from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon

    stare, wind = synthetic_stare_inputs
    missing = np.full(stare.sizes["time"], np.datetime64("NaT"), dtype="datetime64[ns]")
    with pytest.raises(ValueError, match="at least one valid timestamp"):
        retrieve_stare_epsilon(
            stare.assign_coords(time=missing), wind, settings=StareRetrievalSettings()
        )


def test_stare_autocovariance_bins_include_start_and_exclude_end():
    from lidar_wind_toolbox.stare.calculation import binned_autocovariances

    times = pd.to_datetime(
        [
            "2024-07-20 00:00",
            "2024-07-20 00:05",
            "2024-07-20 00:10",
            "2024-07-20 00:15",
            "2024-07-20 00:20",
        ]
    )
    values = xr.DataArray(
        [[1.0], [3.0], [10.0], [14.0], [1000.0]],
        dims=("time", "height"),
        coords={"time": times, "height": [100.0]},
    )
    bins = pd.date_range("2024-07-20 00:00", periods=3, freq="10min")

    result = binned_autocovariances(values, bins=bins, lags=[0])

    # The groups are [1, 3] and [10, 14]; 1000 is at the final, excluded end.
    np.testing.assert_allclose(result.values[:, :, 0], [[1.0, 4.0]])


def test_stare_and_vad_share_output_times_and_bounds(synthetic_stare_inputs):
    from datetime import timedelta

    from lidar_wind_toolbox.domain.calculation.time_grid import build_time_grid
    from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon

    stare, wind = synthetic_stare_inputs
    settings = StareRetrievalSettings(
        snr_limit=0, n_negatives=100, u_time_smooth=1, u_height_smooth=1, min_sigma2=0
    )
    start = datetime(2024, 7, 20, tzinfo=UTC)
    end = start + timedelta(minutes=20)
    result = retrieve_stare_epsilon(stare, wind, settings=settings, start=start, end=end)
    grid = build_time_grid(stare.time.values, start, end, settings.averaging_minutes)

    np.testing.assert_array_equal(result.time.values, grid.timestamps)
    np.testing.assert_array_equal(result.time_bnds.values, grid.bounds)
    assert result.time.attrs["units"] == "seconds since 1970-01-01 00:00:00"
    assert result.time.attrs["bounds"] == "time_bnds"


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (datetime(2024, 7, 20, tzinfo=UTC), datetime(2024, 7, 20, tzinfo=UTC)),
        (datetime(2024, 7, 20, 0, 10, tzinfo=UTC), datetime(2024, 7, 20, tzinfo=UTC)),
        (datetime(2024, 7, 20, tzinfo=UTC), datetime(2024, 7, 20, 0, 10, 1, tzinfo=UTC)),
    ],
)
def test_typed_stare_rejects_invalid_window(synthetic_stare_inputs, start, end):
    from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon

    stare, wind = synthetic_stare_inputs
    with pytest.raises(ValueError):
        retrieve_stare_epsilon(stare, wind, settings=StareRetrievalSettings(), start=start, end=end)


def test_inferred_stare_window_includes_sample_at_midnight(synthetic_stare_inputs):
    from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon

    stare, wind = synthetic_stare_inputs
    midnight = stare.isel(time=[-1]).assign_coords(time=[np.datetime64("2024-07-21T00:00")])
    stare = xr.concat([stare, midnight], dim="time")
    settings = StareRetrievalSettings(
        snr_limit=0, n_negatives=100, u_time_smooth=1, u_height_smooth=1, min_sigma2=0
    )

    result = retrieve_stare_epsilon(stare, wind, settings=settings)

    assert result.sizes["time"] == 288
    assert result.n_samples.values[144, 0] == 1


@pytest.mark.parametrize(
    "start", [datetime(2024, 10, 27, 0, 50, tzinfo=UTC), datetime(2024, 3, 31, 0, 50, tzinfo=UTC)]
)
def test_stare_dst_transition_matches_equivalent_utc_window(synthetic_stare_inputs, start):
    from datetime import timedelta
    from zoneinfo import ZoneInfo

    from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon

    stare, wind = synthetic_stare_inputs
    end = start + timedelta(minutes=20)
    stare = stare.assign_coords(
        time=pd.date_range(start.replace(tzinfo=None), periods=201, freq="6s")
    )
    wind = wind.assign_coords(
        time=pd.date_range(
            (start - timedelta(minutes=10)).replace(tzinfo=None), periods=4, freq="10min"
        )
    )
    settings = StareRetrievalSettings(
        snr_limit=0, n_negatives=100, u_time_smooth=1, u_height_smooth=1, min_sigma2=0
    )
    expected = retrieve_stare_epsilon(stare, wind, settings=settings, start=start, end=end)
    london = ZoneInfo("Europe/London")
    local_stare = stare.assign_coords(
        time=pd.DatetimeIndex(stare.time.values).tz_localize("UTC").tz_convert(london)
    )
    local_wind = wind.assign_coords(
        time=pd.DatetimeIndex(wind.time.values).tz_localize("UTC").tz_convert(london)
    )
    actual = retrieve_stare_epsilon(
        local_stare,
        local_wind,
        settings=settings,
        start=start.astimezone(london),
        end=end.astimezone(london),
    )
    xr.testing.assert_identical(actual, expected)
    np.testing.assert_array_equal(actual.time.values, [start.timestamp() + 600, end.timestamp()])


def test_stare_quicklook_times_accept_unix_seconds():
    from lidar_wind_toolbox.stare.quicklooks import _quicklook_times

    numeric = xr.Dataset(coords={"time": [1721434200.0, 1721434800.0]})
    expected = np.array(["2024-07-20T00:10", "2024-07-20T00:20"], dtype="datetime64[s]")
    np.testing.assert_array_equal(
        _quicklook_times(numeric).to_numpy().astype("datetime64[s]"), expected
    )


def test_stare_accepts_named_time_coordinate_on_existing_time_dimension(synthetic_stare_inputs):
    from datetime import timedelta

    from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon

    stare, wind = synthetic_stare_inputs
    alias = stare.assign_coords(timestamp=("time", stare.time.values))
    common = dict(snr_limit=0, n_negatives=100, u_time_smooth=1, u_height_smooth=1, min_sigma2=0)
    start = datetime(2024, 7, 20, tzinfo=UTC)
    end = start + timedelta(minutes=20)
    expected = retrieve_stare_epsilon(
        stare, wind, settings=StareRetrievalSettings(**common), start=start, end=end
    )
    actual = retrieve_stare_epsilon(
        alias,
        wind,
        settings=StareRetrievalSettings(time_name="timestamp", **common),
        start=start,
        end=end,
    )
    xr.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("missing_input", ["stare", "wind"])
def test_stare_ignores_missing_time_coordinates(synthetic_stare_inputs, missing_input):
    from datetime import timedelta

    from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon

    stare, wind = synthetic_stare_inputs
    source = stare if missing_input == "stare" else wind
    values = source.time.values.astype("datetime64[ns]").copy()
    values[0] = np.datetime64("NaT")
    with_missing = source.assign_coords(time=values)
    without_missing = source.isel(time=slice(1, None))
    settings = StareRetrievalSettings(
        snr_limit=0, n_negatives=100, u_time_smooth=1, u_height_smooth=1, min_sigma2=0
    )
    start = datetime(2024, 7, 20, tzinfo=UTC)
    end = start + timedelta(minutes=20)
    if missing_input == "stare":
        actual = retrieve_stare_epsilon(with_missing, wind, settings=settings, start=start, end=end)
        expected = retrieve_stare_epsilon(
            without_missing, wind, settings=settings, start=start, end=end
        )
    else:
        actual = retrieve_stare_epsilon(
            stare, with_missing, settings=settings, start=start, end=end
        )
        expected = retrieve_stare_epsilon(
            stare, without_missing, settings=settings, start=start, end=end
        )
    xr.testing.assert_identical(actual, expected)
