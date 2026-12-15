"""Regression checks for the experimental stare CLI and quicklooks.

These tests use small, synthetic Level-2 grids; they are not scientific validation.
"""

import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from lidar_wind_toolbox.command_line import main
from lidar_wind_toolbox.config import config
from lidar_wind_toolbox.hpl2netCDF_client import hpl2netCDFClient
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


def test_stareql_missing_l2_does_not_create_output_dir(tmp_path):
    cfg = tmp_path / "config.conf"
    cfg.write_text(f"NC_STARE_L2_PATH = {tmp_path / 'output'}\nNC_STARE_L2_BASENAME = stare_\n")
    client = hpl2netCDFClient(str(cfg), "starewql", DATE)
    with pytest.raises(FileNotFoundError, match="Missing stare L2"):
        client.stareql()
    assert not (tmp_path / "output").exists()


def test_stareql_reuses_existing_l2(tmp_path, synthetic_stare_l2):
    cfg = tmp_path / "config.conf"
    root = tmp_path / "l2"
    expected = root / "2024" / "202407" / "stare_20240720.nc"
    expected.parent.mkdir(parents=True)
    expected.write_bytes(synthetic_stare_l2.read_bytes())
    cfg.write_text(
        f"NC_STARE_L2_PATH = {root}\nNC_STARE_L2_BASENAME = stare_\n"
        f"NC_STARE_L2_QL_PATH = {tmp_path / 'ql'}\n"
        "NC_STARE_L2_QL_BASENAME = trial_\n"
    )
    client = hpl2netCDFClient(str(cfg), "starewql", DATE)
    result = client.stareql()
    assert len(result) == 3
    assert all(Path(v).is_file() for v in result.values())


@pytest.mark.parametrize(
    "cmd,expected",
    [
        ("l1_stare_l2", "dailystare"),
        ("l1_stare_l2wql", "dailystarewql"),
        ("starewql", "stareql"),
    ],
)
def test_stare_command_dispatch(cmd, expected):
    with patch("lidar_wind_toolbox.command_line.hpl2netCDFClient") as client_class:
        with patch.object(
            sys, "argv", ["hpl2netCDF-client", "-u", "site.conf", "-d", "2024-07-20", "-c", cmd]
        ):
            main()
        client = client_class.return_value
        getattr(client, expected).assert_called_once_with()
        for other in {"dailystare", "dailystarewql", "stareql"} - {expected}:
            getattr(client, other).assert_not_called()


def test_cli_requires_explicit_configuration():
    with patch.object(sys, "argv", ["hpl2netCDF-client", "-d", "2024-07-20", "-c", "starewql"]):
        with pytest.raises(SystemExit) as ex:
            main()
    assert ex.value.code == 2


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
    assert internal.sizes == {"time": 2, "height": 8}
    np.testing.assert_allclose(
        internal.epsilon.values[0, :3], [6.72186666e-5, 2.11130706e-4, 1.16134855e-5], rtol=1e-5
    )
    output = stare_output_to_xarray(internal)
    target = tmp_path / "stare.nc"
    output.to_netcdf(target, encoding={name: {"zlib": True} for name in output.data_vars})
    with xr.open_dataset(target) as reopened:
        np.testing.assert_allclose(reopened.epsilon, internal.epsilon, rtol=1e-6)
        np.testing.assert_array_equal(reopened.qepsilon, internal.qepsilon)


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
    assert result.sizes == {"time": 144, "height": 8}
    np.testing.assert_allclose(
        result.epsilon.values[0, :3], [6.72186666e-5, 2.11130706e-4, 1.16134855e-5], rtol=1e-5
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
        stare, wind, settings=settings, start=DATE, end=DATE + timedelta(days=1)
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
        stare, wind, settings=settings, start=DATE, end=DATE + timedelta(days=1)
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
        assert result.sizes == {"time": 144, "height": 8}
        np.testing.assert_allclose(
            result.epsilon.values[0, :3],
            [6.72186666e-5, 2.11130706e-4, 1.16134855e-5],
            rtol=1e-5,
        )
        assert "config" in result
