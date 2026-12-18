from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from lidar_wind_toolbox.adapter.common import (
    NormalizedRadialData,
    build_normalized_radial_dataset,
)
from lidar_wind_toolbox.domain.constants import SPEED_OF_LIGHT
from lidar_wind_toolbox.models import InstrumentMetadata, WindCubeLevel1ReaderSettings
from lidar_wind_toolbox.retrieval.uncertainty import calc_sigma_single


def read_wc_type(file_content: bytes) -> xr.Dataset | Literal[False]:
    try:
        ds_root = xr.open_dataset(file_content)
    except OSError:
        print("corrupted netCDF: '{}'")
        return False
    sweep_list = list(ds_root.sweep_group_name.data)
    ds_ind = xr.concat(
        (
            xr.open_dataset(file_content, group=sweep_ii, decode_times=False)
            for sweep_ii in sweep_list
        ),
        dim="time",
        data_vars="minimal",
        compat="override",
        coords="minimal",
    )
    return ds_ind


def read_wcsradial(file_content: bytes, confDict: dict[str, str]) -> xr.Dataset | Literal[False]:
    """Compatibility adapter for fixed-scan configuration dictionaries."""
    instrument = InstrumentMetadata(
        system="windcube",
        instrument_type="",
        instrument_serial_number="",
        latitude_deg=float(confDict["SYSTEM_LATITUDE"]),
        longitude_deg=float(confDict["SYSTEM_LONGITUDE"]),
        altitude_m=float(confDict["SYSTEM_ALTITUDE"]),
        wavelength_m=float(confDict["SYSTEM_WAVELENGTH"]),
    )
    settings = WindCubeLevel1ReaderSettings(
        range_gate_length=float(confDict["RANGE_GATE_LENGTH"]),
        pulse_duration_s=float(confDict["PULS_DURATION"]),
        points_per_gate=int(confDict["NUMBER_OF_GATE_POINTS"]),
        pulses_per_direction=int(confDict["PULSES_PER_DIRECTION"]),
        pulse_repetition_frequency_hz=float(confDict["PULS_REPETITION_FREQ"]),
        fft_points=int(confDict["FFT_POINTS"]),
        focus_m=float(confDict["FOCUS"]),
    )
    return read_wcsradial_typed(
        file_content,
        instrument=instrument,
        settings=settings,
        overlapping_gates=bool(int(confDict.get("OVERLAPPING_GATES", "0"))),
    )


def read_wcsradial_typed(
    file_content: bytes,
    *,
    instrument: InstrumentMetadata,
    settings: WindCubeLevel1ReaderSettings,
    overlapping_gates: bool = False,
) -> xr.Dataset | Literal[False]:
    """Normalize a fixed WindCube CF-radial scan using explicit settings."""
    if settings.range_gate_length is None or settings.focus_m is None:
        raise ValueError("fixed WindCube reader requires range_gate_length and focus_m")
    ## the windcube netCDF l1-files are in cf-radial format
    # this requires a workaround to open to access the radial data,
    # when relying on xarray package alone

    # read root attributes
    try:
        ds_root = xr.open_dataset(file_content)
    except OSError:
        print("corrupted netCDF: '{}'")
        return False

    if "time_reference" in list(ds_root.keys()):
        time_reference = ds_root.time_reference.data
    else:
        time_reference = None
    sweep_list = list(ds_root.sweep_group_name.data)
    # read radial data in sweep group
    ds_tmp = xr.concat(
        (
            xr.open_dataset(file_content, group=sweep_ii, decode_times=False)
            for sweep_ii in sweep_list
        ),
        dim="time",
        data_vars="minimal",
        compat="override",
        coords="minimal",
    )
    if time_reference is None:
        time_reference = ds_tmp.time_reference.data

    divisor = settings.points_per_gate if overlapping_gates else 1
    range_values = (
        (ds_tmp.gate_index.data.astype(int) / divisor + 0.5) * settings.range_gate_length
    ).astype("f4")
    range_gate_half_width = (np.float32(settings.pulse_duration_s) * SPEED_OF_LIGHT / 4).astype(
        "f4"
    )
    range_bounds = np.array(
        [range_values - range_gate_half_width, range_values + range_gate_half_width]
    ).T
    gate_time_interval = 2 * (range_bounds[0, 1] - range_bounds[0, 0]) / SPEED_OF_LIGHT
    range_coordinate_values = ds_tmp.range.data.astype("f4")

    zenith_values = np.array([90 - ds_root.sweep_fixed_angle.data[0]] * ds_tmp.time.size)
    radial_velocity_span = (ds_tmp.radial_wind_speed.max() - ds_tmp.radial_wind_speed.min()).data

    ## calculate measurement uncertainty
    sigma_tmp = calc_sigma_single(
        ds_tmp.cnr.data,
        int(settings.points_per_gate),
        int(settings.pulses_per_direction),
        (radial_velocity_span / 2).astype("f4"),
        1.316,
    )
    intensity_values = (10 ** (ds_tmp.cnr.data / 10) + 1).astype("f4")
    beta_values = ds_tmp.relative_beta.data.astype("f4")
    spectral_width_values = ds_tmp.doppler_spectrum_width.data.astype("f4")
    azimuth_values = ds_tmp.azimuth.data.astype("f4")
    time_units = "seconds since {}".format(
        pd.to_datetime(time_reference).strftime("%Y-%m-%d %H:%M:%S")
    )
    velocity_resolution = (radial_velocity_span / float(settings.fft_points)).astype("f4")
    nyquist_frequency = (radial_velocity_span / float(instrument.wavelength_m)).astype("f4")
    nyquist_velocity = (radial_velocity_span / 2).astype("f4")
    sampling_frequency = np.float32(settings.points_per_gate) / gate_time_interval
    frequency_resolution = (sampling_frequency / float(settings.fft_points)).astype("f4")
    return build_normalized_radial_dataset(
        NormalizedRadialData(
            radial_velocity=ds_tmp.radial_wind_speed.data,
            radial_velocity_error=sigma_tmp.astype("f4"),
            intensity=intensity_values,
            beta=beta_values,
            spectral_width=spectral_width_values,
            azimuth=azimuth_values,
            zenith=zenith_values.astype("f4"),
            time=ds_tmp.time.data,
            time_units=time_units,
            range=range_coordinate_values,
            range_bounds=range_bounds.astype("f4"),
            lat=np.float32(instrument.latitude_deg),
            lon=np.float32(instrument.longitude_deg),
            altitude=np.float32(instrument.altitude_m),
            wavelength=np.float32(instrument.wavelength_m),
            pulse_duration=np.float32(settings.pulse_duration_s),
            number_of_fft_points=np.float32(settings.fft_points),
            number_of_range_gates=np.float32(ds_tmp.dims["range"]),
            range_gate_length=np.float32(ds_tmp.range_gate_length.data),
            points_per_range_gate=np.float32(settings.points_per_gate),
            pulse_repetition_frequency=np.float32(settings.pulse_repetition_frequency_hz),
            pulses_per_direction=np.float32(settings.pulses_per_direction),
            focus=np.float32(settings.focus_m),
            velocity_resolution=velocity_resolution,
            nyquist_frequency=nyquist_frequency,
            nyquist_velocity=nyquist_velocity,
            sampling_frequency=sampling_frequency,
            frequency_resolution=frequency_resolution,
            gate_time_interval=gate_time_interval,
        )
    )
