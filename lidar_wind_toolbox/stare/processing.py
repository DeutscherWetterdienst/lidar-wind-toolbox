from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from lidar_wind_toolbox.domain.models.time_values import normalize_time_values
from lidar_wind_toolbox.domain.time import normalize_utc
from lidar_wind_toolbox.stare.calculation import (
    _ensure_height_dim,
    _replace_time_bins_with_ends,
    build_u_for_epsilon_xr,
    estimate_epsilon_from_vertical_stare,
    screen_stare_dv_with_snr,
)
from lidar_wind_toolbox.stare.calculation import (
    add_epsilon_uncertainty as add_epsilon_uncertainty,
)

# -----------------------------------------------------------------------------
# Small config helpers
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# Path / filename helpers
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# Core retrieval orchestration
# -----------------------------------------------------------------------------


def _normalize_dataset_time(dataset, name):
    coord = dataset[name]
    if coord.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional time coordinate")
    dim = coord.dims[0]
    values = normalize_time_values(np.asarray(coord.data))
    valid = ~np.isnat(values)
    if not valid.any():
        raise ValueError(f"{name} must contain at least one valid timestamp")
    normalized = dataset.assign_coords({name: (dim, values)})
    return normalized.isel({dim: np.flatnonzero(valid)})


def _normalize_bound(value):
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None and stamp.utcoffset() is not None:
        return pd.Timestamp(normalize_utc(stamp)).tz_localize(None)
    return stamp


def lvl2_stare_epsilon(
    ds_stare: xr.Dataset,
    ds_wind: xr.Dataset,
    *,
    date_start=None,
    date_end=None,
    binsize="10min",
    dv_name="dv",
    intensity_name="intensity",
    range_name="range",
    time_name="time",
    wind_name="wspeed",
    stare_elevation_deg=90.0,
    wind_support_elevation_deg=75.0,
    snr_limit=5.0,
    n_negatives=5,
    noise_min=1e-12,
    noise_smooth_min=1e-12,
    u_min=0.1,
    u_time_smooth=5,
    u_height_smooth=3,
    u_use_median=True,
    lags=np.arange(0, 4),
    fit_lags=slice(1, 3),
    sample_spacing_seconds=6.0,
    beam_divergence_half_angle_rad=0.0,
    min_sigma2=1e-7,
):
    """
    Full in-memory stare Level-2 retrieval.

    Returns an internal dataset with diagnostics.
    """
    ds_stare = _normalize_dataset_time(ds_stare, time_name)
    ds_wind = _normalize_dataset_time(ds_wind, "time")
    from lidar_wind_toolbox.domain.calculation.time_grid import build_time_grid

    t = pd.to_datetime(ds_stare[time_name].values)
    date_start = _normalize_bound(date_start)
    date_end = _normalize_bound(date_end)
    if date_start is None:
        date_start = pd.Timestamp(t.min()).floor("D")
    if date_end is None:
        date_end = pd.Timestamp(t.max()).floor("D") + pd.Timedelta(days=1)

    duration = pd.to_timedelta(binsize)
    if duration <= pd.Timedelta(0) or duration % pd.Timedelta(minutes=1):
        raise ValueError("binsize must be a positive whole number of minutes")
    grid = build_time_grid(
        ds_stare[time_name].values,
        date_start,
        date_end,
        int(duration / pd.Timedelta(minutes=1)),
    )
    bins = pd.DatetimeIndex(grid.edges)

    stare_ds = xr.Dataset(
        {
            "dv": ds_stare[dv_name],
            "snr": ds_stare[intensity_name] - 1,
        },
        coords={
            "time": ds_stare[time_name],
            "range": ds_stare[range_name],
        },
    )

    stare_scr = screen_stare_dv_with_snr(
        stare_ds,
        dv_name="dv",
        snr_name="snr",
        range_name="range",
        time_name="time",
        snr_limit=snr_limit,
        n_negatives=n_negatives,
        noise_min=noise_min,
        noise_smooth_min=noise_smooth_min,
    )

    U_in = ds_wind[wind_name]
    if "height" not in U_in.dims and "range" in U_in.dims:
        U_in = _ensure_height_dim(U_in, elevation_deg=wind_support_elevation_deg)

    U_eps, U_eps_fill_flag = build_u_for_epsilon_xr(
        U=U_in.load(),
        min_u=u_min,
        time_smooth=u_time_smooth,
        height_smooth=u_height_smooth,
        use_median=u_use_median,
        interp_time=True,
        interp_height=True,
        nearest_fallback=True,
    )

    eps_ds = estimate_epsilon_from_vertical_stare(
        dv=stare_scr["dv_screened"].load(),
        U=U_eps,
        bins=bins,
        lags=lags,
        fit_lags=fit_lags,
        dim="time",
        sample_spacing_seconds=sample_spacing_seconds,
        beam_divergence_half_angle_rad=beam_divergence_half_angle_rad,
        min_u=u_min,
        min_sigma2=min_sigma2,
        elevation_deg=stare_elevation_deg,
    )

    snr_scr = _ensure_height_dim(stare_scr["snr_screened"], elevation_deg=stare_elevation_deg)
    screen_mask = _ensure_height_dim(stare_scr["screen_mask"], elevation_deg=stare_elevation_deg)

    snr_binned = snr_scr.groupby_bins("time", bins, right=False, include_lowest=True).median("time")
    snr_binned = _replace_time_bins_with_ends(
        snr_binned, bins=bins, old_dim="time_bins", new_dim="time"
    )
    snr_binned = _ensure_height_dim(snr_binned, elevation_deg=stare_elevation_deg)

    screen_fraction = screen_mask.groupby_bins("time", bins, right=False, include_lowest=True).mean(
        "time"
    )
    screen_fraction = _replace_time_bins_with_ends(
        screen_fraction, bins=bins, old_dim="time_bins", new_dim="time"
    )
    screen_fraction = _ensure_height_dim(screen_fraction, elevation_deg=stare_elevation_deg)

    w_mean = _ensure_height_dim(stare_scr["dv_screened"], elevation_deg=stare_elevation_deg)
    w_mean = w_mean.groupby_bins("time", bins, right=False, include_lowest=True).mean("time")
    w_mean = _replace_time_bins_with_ends(w_mean, bins=bins, old_dim="time_bins", new_dim="time")
    w_mean = _ensure_height_dim(w_mean, elevation_deg=stare_elevation_deg)

    n_samples = _ensure_height_dim(
        stare_scr["dv_screened"].notnull(), elevation_deg=stare_elevation_deg
    )
    n_samples = n_samples.groupby_bins("time", bins, right=False, include_lowest=True).sum("time")
    n_samples = _replace_time_bins_with_ends(
        n_samples, bins=bins, old_dim="time_bins", new_dim="time"
    )
    n_samples = _ensure_height_dim(n_samples, elevation_deg=stare_elevation_deg)

    eps_ds["horizontal_wind_speed_for_epsilon"] = U_eps.interp(
        time=eps_ds["time"],
        height=eps_ds["height"],
        kwargs={"fill_value": np.nan},
    )

    eps_ds["u_fill_flag"] = U_eps_fill_flag.interp(
        time=eps_ds["time"],
        height=eps_ds["height"],
        method="nearest",
        kwargs={"fill_value": 5},
    ).astype(np.int8)

    eps_ds["snr_median"] = snr_binned.interp(
        time=eps_ds["time"],
        height=eps_ds["height"],
        kwargs={"fill_value": np.nan},
    )

    eps_ds["screen_fraction"] = screen_fraction.interp(
        time=eps_ds["time"],
        height=eps_ds["height"],
        kwargs={"fill_value": np.nan},
    )

    eps_ds["w_mean"] = w_mean.interp(
        time=eps_ds["time"],
        height=eps_ds["height"],
        kwargs={"fill_value": np.nan},
    )

    eps_ds["n_samples"] = n_samples.interp(
        time=eps_ds["time"],
        height=eps_ds["height"],
        method="nearest",
        kwargs={"fill_value": np.nan},
    )

    # Negative noise-corrected variance is not a physical standard deviation.
    eps_ds["w_std"] = np.sqrt(
        eps_ds["atmospheric_variance"].where(eps_ds["atmospheric_variance"] >= 0)
    )

    eps_ds["time_bnds"] = (("time", "nv"), np.column_stack((bins[:-1].values, bins[1:].values)))
    eps_ds["time"].attrs["bounds"] = "time_bnds"

    eps_ds.attrs["level2_product"] = "stare_epsilon"
    eps_ds.attrs["binsize"] = str(binsize)
    eps_ds.attrs["elevation_deg"] = float(stare_elevation_deg)
    eps_ds.attrs["snr_limit"] = float(snr_limit)
    eps_ds.attrs["sample_spacing_seconds"] = float(sample_spacing_seconds)
    eps_ds.attrs["stare_elevation_deg"] = float(stare_elevation_deg)
    eps_ds.attrs["wind_support_elevation_deg"] = float(wind_support_elevation_deg)

    return eps_ds


def stare_output_to_xarray(eps_ds):
    """
    Convert internal stare dataset into final Level-2 style dataset.
    """
    time_values = normalize_time_values(np.asarray(eps_ds["time"].data))
    time_seconds = time_values.astype(np.int64).astype(np.float64) / 1_000_000_000
    out = xr.Dataset(
        {
            "epsilon": (
                ["time", "height"],
                np.float32(eps_ds["epsilon"].values),
                {"units": "m2 s-3", "long_name": "TKE dissipation rate", "_FillValue": -999.0},
            ),
            "qepsilon": (
                ["time", "height"],
                eps_ds["qepsilon"].values.astype(np.int8),
                {
                    "long_name": "quality_flag_epsilon",
                    "flag_values": np.arange(0, 2).astype(np.int8),
                    "flag_meanings": "quality_bad quality_good",
                    "_FillValue": np.array(-128).astype(np.int8),
                },
            ),
            "w_mean": (
                ["time", "height"],
                np.float32(eps_ds["w_mean"].values),
                {
                    "units": "m s-1",
                    "standard_name": "upward_air_velocity",
                    "long_name": "Mean vertical velocity from screened stare measurements",
                    "_FillValue": -999.0,
                },
            ),
            "w_std": (
                ["time", "height"],
                np.float32(eps_ds["w_std"].values),
                {
                    "units": "m s-1",
                    "long_name": "Noise-corrected standard deviation of vertical velocity",
                    "_FillValue": -999.0,
                },
            ),
            "n_samples": (
                ["time", "height"],
                np.float32(eps_ds["n_samples"].values),
                {
                    "units": "1",
                    "long_name": "Number of screened stare samples in averaging interval",
                    "_FillValue": -999.0,
                },
            ),
            "total_variance": (
                ["time", "height"],
                np.float32(eps_ds["total_variance"].values),
                {
                    "units": "m2 s-2",
                    "long_name": "Total variance of vertical velocity",
                    "_FillValue": -999.0,
                },
            ),
            "atmospheric_variance": (
                ["time", "height"],
                np.float32(eps_ds["atmospheric_variance"].values),
                {
                    "units": "m2 s-2",
                    "long_name": "Noise-corrected atmospheric variance of vertical velocity",
                    "_FillValue": -999.0,
                },
            ),
            "noise_variance": (
                ["time", "height"],
                np.float32(eps_ds["noise_variance"].values),
                {
                    "units": "m2 s-2",
                    "long_name": "Noise variance of vertical velocity",
                    "_FillValue": -999.0,
                },
            ),
            "horizontal_wind_speed_for_epsilon": (
                ["time", "height"],
                np.float32(eps_ds["horizontal_wind_speed_for_epsilon"].values),
                {
                    "units": "m s-1",
                    "long_name": "Horizontal wind speed used for epsilon estimation",
                    "_FillValue": -999.0,
                },
            ),
            "u_fill_flag": (
                ["time", "height"],
                eps_ds["u_fill_flag"].values.astype(np.int8),
                {
                    "long_name": "fill_flag_for_wind_speed_used_in_epsilon",
                    "flag_values": np.arange(0, 6).astype(np.int8),
                    "flag_meanings": "original_valid smoothed_original interpolated_time interpolated_height nearest_fallback missing",
                    "_FillValue": np.array(-128).astype(np.int8),
                },
            ),
            "snr_median": (
                ["time", "height"],
                np.float32(eps_ds["snr_median"].values),
                {"units": "1", "long_name": "Median screened SNR", "_FillValue": -999.0},
            ),
            "screen_fraction": (
                ["time", "height"],
                np.float32(eps_ds["screen_fraction"].values),
                {
                    "units": "1",
                    "long_name": "Fraction of valid screened stare samples",
                    "_FillValue": -999.0,
                },
            ),
        },
        coords={
            "time": ("time", time_seconds),
            "height": eps_ds["height"],
        },
    )
    out["time"].attrs["units"] = "seconds since 1970-01-01 00:00:00"
    if "time_bnds" in eps_ds:
        bounds = normalize_time_values(np.asarray(eps_ds["time_bnds"].data))
        out["time_bnds"] = (
            ("time", "nv"),
            bounds.astype(np.int64).astype(np.float64) / 1_000_000_000,
        )
        out["time"].attrs["bounds"] = "time_bnds"

    optional_float_vars = [
        "epsilon_uncertainty",
        "atmospheric_variance_uncertainty",
        "horizontal_wind_speed_for_epsilon_uncertainty",
    ]
    for name in optional_float_vars:
        if name in eps_ds:
            out[name] = (
                ["time", "height"],
                np.float32(eps_ds[name].values),
                {"_FillValue": -999.0},
            )

    for name in out.data_vars:
        if np.issubdtype(out[name].dtype, np.floating):
            arr = out[name].values
            arr[~np.isfinite(arr)] = -999.0
            out[name].values[:] = arr

    return out
