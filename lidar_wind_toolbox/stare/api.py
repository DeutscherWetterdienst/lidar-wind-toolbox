"""Typed, in-memory API for experimental vertical-stare processing."""

from datetime import datetime
from pathlib import Path

import xarray as xr

from lidar_wind_toolbox.domain.time import normalize_utc
from lidar_wind_toolbox.io_functions import write_dataset
from lidar_wind_toolbox.stare.calculation import add_epsilon_uncertainty
from lidar_wind_toolbox.stare.processing import lvl2_stare_epsilon, stare_output_to_xarray
from lidar_wind_toolbox.stare.settings import StareRetrievalSettings


def _retrieve_stare_internal(
    stare: xr.Dataset,
    wind: xr.Dataset,
    *,
    settings: StareRetrievalSettings,
    start: datetime | None = None,
    end: datetime | None = None,
) -> xr.Dataset:
    binsize = f"{settings.averaging_minutes}min"
    result = lvl2_stare_epsilon(
        ds_stare=stare,
        ds_wind=wind,
        date_start=start,
        date_end=end,
        binsize=binsize,
        dv_name=settings.dv_name,
        intensity_name=settings.intensity_name,
        range_name=settings.range_name,
        time_name=settings.time_name,
        wind_name=settings.wind_name,
        stare_elevation_deg=settings.stare_elevation_deg,
        wind_support_elevation_deg=settings.wind_support_elevation_deg,
        snr_limit=settings.snr_limit,
        n_negatives=settings.n_negatives,
        noise_min=settings.noise_min,
        noise_smooth_min=settings.noise_smooth_min,
        u_min=settings.u_min,
        u_time_smooth=settings.u_time_smooth,
        u_height_smooth=settings.u_height_smooth,
        u_use_median=settings.u_use_median,
        lags=settings.lags,
        fit_lags=slice(*settings.fit_lags),
        sample_spacing_seconds=settings.sample_spacing_seconds,
        beam_divergence_half_angle_rad=settings.beam_divergence_half_angle_rad,
        min_sigma2=settings.min_sigma2,
    )
    if settings.add_epsilon_uncertainty:
        result = add_epsilon_uncertainty(
            result,
            binsize=binsize,
            sample_spacing_seconds=settings.sample_spacing_seconds,
            beam_divergence_half_angle_rad=settings.beam_divergence_half_angle_rad,
            min_samples=settings.epsilon_min_samples,
        )
    return result


def retrieve_stare_epsilon(
    stare: xr.Dataset,
    wind: xr.Dataset,
    *,
    settings: StareRetrievalSettings,
    start: datetime | None = None,
    end: datetime | None = None,
) -> xr.Dataset:
    """Return an in-memory Level-2 stare product, using wind L2 as support.

    Explicit bounds must be timezone-aware; omitted edges are inferred in UTC.
    This function does not open or write files, but lazy inputs may load data
    from their source. The product contains no legacy config provenance.
    """
    if start is not None:
        start = normalize_utc(start)
    if end is not None:
        end = normalize_utc(end)
    internal = _retrieve_stare_internal(stare, wind, settings=settings, start=start, end=end)
    return stare_output_to_xarray(internal)


def run_stare_files(
    stare_path: Path,
    wind_path: Path,
    output_path: Path,
    *,
    settings: StareRetrievalSettings,
    start: datetime | None = None,
    end: datetime | None = None,
    overwrite: bool = True,
) -> Path:
    """Retrieve a Stare product from explicit input files and write it to output_path."""
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}")
    with xr.open_dataset(stare_path) as stare, xr.open_dataset(wind_path) as wind:
        result = retrieve_stare_epsilon(stare, wind, settings=settings, start=start, end=end)
        write_dataset(result, output_path)
    return output_path
