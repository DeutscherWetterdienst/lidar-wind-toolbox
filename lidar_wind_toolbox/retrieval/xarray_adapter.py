"""Thin xarray adapters for the NumPy retrieval domain model."""

from __future__ import annotations

import numpy as np
import xarray as xr

from lidar_wind_toolbox.domain.constants import SPEED_OF_LIGHT
from lidar_wind_toolbox.domain.models import (
    LidarScan,
    WindRetrievalResult,
)
from lidar_wind_toolbox.domain.models.time_values import normalize_time_values


def halo_scan(dataset: xr.Dataset, range_gate_length: float) -> LidarScan:
    elevation = 90 - np.asarray(dataset["zenith"].data)
    radial = np.asarray(dataset["dv"].data)

    range_values = np.asarray(dataset["range"].data)
    median_elevation = np.nanmedian(np.sin(np.deg2rad(elevation)))
    height = median_elevation * range_values

    return LidarScan(
        time=normalize_time_values(np.asarray(dataset["time"].data)),
        azimuth_angle=np.asarray(dataset["azi"].data),
        elevation_angle=elevation,
        radial_velocity=radial,
        signal_to_noise_ratio=np.asarray(dataset["intensity"].data) - 1,
        attenuated_backscatter_beta=np.asarray(dataset["beta"].data),
        radial_range=np.asarray(dataset["range"].data),
        range_bounds=np.asarray(dataset["range_bnds"].data).copy(),
        spectral_width=(np.asarray(dataset["delv"].data) if "delv" in dataset else None),
        pulse_repetition_frequency=float(np.asarray(dataset["prf"].data)),
        samples_per_gate=float(np.asarray(dataset["nsmpl"].data)),
        bandwidth=float(np.asarray(dataset["nqv"].data)),
        height_above_instrument=height,
        gate_length=range_gate_length,
    )


def windcube_scan(dataset: xr.Dataset) -> LidarScan:
    radial = np.asarray(dataset["radial_wind_speed"].data)
    range_values = np.asarray(dataset["range"].data)
    radial_range = range_values[0] if range_values.ndim == 2 else range_values
    gate_length = float(np.asarray(dataset["range_gate_length"].data))
    if "measurement_height" in dataset:
        measurement_height = np.asarray(dataset["measurement_height"].data)
        height = measurement_height[0] if measurement_height.ndim == 2 else measurement_height
    else:
        calculated_height = np.sin(np.deg2rad(np.asarray(dataset["elevation"].data)))
        height = np.nanmedian(calculated_height) * radial_range
    range_bounds = np.column_stack((height - gate_length / 2, height + gate_length / 2))
    return LidarScan(
        time=normalize_time_values(np.asarray(dataset["time"].data)),
        azimuth_angle=np.asarray(dataset["azimuth"].data),
        elevation_angle=np.asarray(dataset["elevation"].data),
        radial_velocity=radial,
        signal_to_noise_ratio=10 ** (np.asarray(dataset["cnr"].data) / 10),
        attenuated_backscatter_beta=(
            np.asarray(dataset["relative_beta"].data)
            if "relative_beta" in dataset
            else np.ones_like(radial)
        ),
        radial_range=radial_range,
        range_bounds=range_bounds,
        spectral_width=(
            np.asarray(dataset["doppler_spectrum_width"].data)
            if "doppler_spectrum_width" in dataset
            else None
        ),
        gate_length=gate_length,
        height_above_instrument=height,
    )


def result_to_xarray(
    result: WindRetrievalResult,
    config: dict[str, str],
    *,
    latitude: float | None = None,
    longitude: float | None = None,
    altitude: float | None = None,
    wavelength: float | None = None,
) -> xr.Dataset:
    """Adapt a legacy config and include its provenance in the output."""
    if latitude is None and "SYSTEM_LATITUDE" in config:
        latitude = float(config["SYSTEM_LATITUDE"])
    if longitude is None and "SYSTEM_LONGITUDE" in config:
        longitude = float(config["SYSTEM_LONGITUDE"])
    if altitude is None and "SYSTEM_ALTITUDE" in config:
        altitude = float(config["SYSTEM_ALTITUDE"])
    if wavelength is None and "SYSTEM_WAVELENGTH" in config:
        wavelength = float(config["SYSTEM_WAVELENGTH"])
    dataset = wind_result_to_xarray(
        result,
        blindzone_gates=int(config.get("BLINDZONE_GATES", 0)),
        include_snr=config.get("EXPERIMENTAL_WIND_RETRIEVAL", "0") == "1",
        latitude=latitude,
        longitude=longitude,
        altitude=altitude,
        wavelength=wavelength,
    )
    dataset["config"] = xr.DataArray(
        "".join(f"{key}={value}\n" for key, value in config.items()),
        attrs={"standard_name": "configuration_file"},
    )
    dataset.attrs["File_Configuration"] = dataset["config"].item()
    return dataset


def wind_result_to_xarray(
    result: WindRetrievalResult,
    *,
    blindzone_gates: int = 0,
    include_snr: bool = False,
    latitude: float | None = None,
    longitude: float | None = None,
    altitude: float | None = None,
    wavelength: float | None = None,
) -> xr.Dataset:
    """Convert a wind result using explicit output options and instrument metadata."""
    n = blindzone_gates
    sl = slice(n, None)
    quality = result.quality[:, sl]
    component_quality = result.component_quality[:, sl]
    values = result.wind[:, sl]
    uncertainties = result.wind_uncertainty[:, sl]

    def numeric(value: np.ndarray, fill: float = -999.0) -> np.ndarray:
        out = np.asarray(value, dtype=np.float32).copy()
        out[~np.isfinite(out)] = fill
        return out

    def flag(value: np.ndarray) -> np.ndarray:
        return np.asarray(value, dtype=np.int8)

    data: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        "wspeed": (("time", "height"), numeric(result.speed[:, sl])),
        "errwspeed": (("time", "height"), numeric(result.speed_uncertainty[:, sl])),
        "wdir": (("time", "height"), numeric(result.direction[:, sl])),
        "errwdir": (("time", "height"), numeric(result.direction_uncertainty[:, sl])),
        "u": (("time", "height"), numeric(values[..., 0])),
        "erru": (("time", "height"), numeric(uncertainties[..., 0])),
        "v": (("time", "height"), numeric(values[..., 1])),
        "errv": (("time", "height"), numeric(uncertainties[..., 1])),
        "w": (("time", "height"), numeric(values[..., 2])),
        "errw": (("time", "height"), numeric(uncertainties[..., 2])),
        "r2": (("time", "height"), numeric(result.r2[:, sl])),
        "cn": (("time", "height"), numeric(result.condition_number[:, sl])),
        "nvrad": (("time", "height"), numeric(result.radial_velocity_count[:, sl])),
        "qwind": (("time", "height"), flag(quality)),
        "qu": (("time", "height"), flag(component_quality[..., 0])),
        "qv": (("time", "height"), flag(component_quality[..., 1])),
        "qw": (("time", "height"), flag(component_quality[..., 2])),
        "binary_dir": (("time", "height"), numeric(result.binary_direction[:, sl])),
        "beta": (("time", "height"), numeric(result.attenuated_backscatter_beta[:, sl])),
        "spec_w": (("time", "height"), numeric(result.spectral_width[:, sl])),
        "time_bnds": (("time", "nv"), result.time_bounds.astype(np.float64)),
        "height_bnds": (("height", "nv"), result.height_bounds[n:].astype(np.float32)),
    }
    if include_snr:
        data["snr"] = (("time", "height"), numeric(result.snr[:, sl]))
        data["snr_min"] = (("time", "height"), numeric(result.snr_min[:, sl]))
        data["snr_max"] = (("time", "height"), numeric(result.snr_max[:, sl]))
    coords = {
        "time": ("time", result.time.astype(np.float64)),
        "height": ("height", result.height[sl].astype(np.float32)),
        "nv": ("nv", np.arange(2, dtype=np.int8)),
    }
    dataset = xr.Dataset(data, coords=coords)
    dataset["time"].attrs.update(
        {"units": "seconds since 1970-01-01 00:00:00", "bounds": "time_bnds"}
    )
    dataset["height"].attrs.update(
        {"units": "m", "bounds": "height_bnds", "standard_name": "height"}
    )
    for name in ("wspeed", "u", "v", "w"):
        dataset[name].attrs["_FillValue"] = -999.0
    if latitude is not None:
        dataset["lat"] = xr.DataArray(np.float32(latitude))
    if longitude is not None:
        dataset["lon"] = xr.DataArray(np.float32(longitude))
    if altitude is not None:
        dataset["zsl"] = xr.DataArray(np.float32(altitude))
    if wavelength is not None:
        dataset["frequency"] = xr.DataArray(np.float32(SPEED_OF_LIGHT / wavelength))
    dataset["hor_width"] = xr.DataArray(
        result.horizontal_width[n:].astype(np.float32), dims=("height",)
    )
    dataset["vert_res"] = xr.DataArray(np.float32(np.nanmean(np.diff(result.height))))
    return dataset
