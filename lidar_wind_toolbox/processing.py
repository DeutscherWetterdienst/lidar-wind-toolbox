import json
from dataclasses import asdict, replace
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

import numpy as np
import xarray as xr

from lidar_wind_toolbox.adapter.halo.reader import HaloReaderSettings, read_halo_typed
from lidar_wind_toolbox.adapter.windcube import read_wc_type
from lidar_wind_toolbox.adapter.windcube.reader import read_wcsradial_typed
from lidar_wind_toolbox.domain.models import RetrievalMethod, RetrievalParameters
from lidar_wind_toolbox.exceptions import UnsupportedScanTypeError
from lidar_wind_toolbox.metadata import add_global_metadata
from lidar_wind_toolbox.models import (
    ProcessingContext,
    ProcessingWindow,
    WindCubeLevel1ReaderSettings,
    WindRetrievalSettings,
)
from lidar_wind_toolbox.readers.file_discovery import sort_scan_files
from lidar_wind_toolbox.retrieval.xarray_adapter import (
    halo_scan,
    wind_result_to_xarray,
    windcube_scan,
)
from lidar_wind_toolbox.time_windows import normalize_utc


def _retrieval_parameters_from_settings(settings: WindRetrievalSettings) -> RetrievalParameters:
    return RetrievalParameters(
        number_of_directions=settings.number_of_directions,
        averaging_minutes=settings.averaging_minutes,
        consensus_range_mps=settings.consensus_range_mps,
        consensus_percentage=settings.consensus_percentage,
        snr_threshold_db=settings.snr_threshold_db,
        minimum_radial_velocities=settings.minimum_radial_velocities,
        condition_number_threshold=settings.condition_number_threshold,
        r2_threshold=settings.r2_threshold,
        blindzone_gates=settings.blindzone_gates,
        azimuth_offset_degree=settings.azimuth_offset_deg,
        excluded_azimuths_degree=settings.excluded_azimuths_deg,
        horizontal_directions=settings.horizontal_directions,
        vertical_consensus_range_mps=settings.vertical_consensus_range_mps,
        vertical_consensus_percentage=settings.vertical_consensus_percentage,
        vertical_snr_threshold_db=settings.vertical_snr_threshold_db,
    )


def read_windcube_scan_files(
    files: list[Path],
    *,
    context: ProcessingContext,
    reader_settings: WindCubeLevel1ReaderSettings,
) -> xr.Dataset:
    """Read and normalize WindCube scan files into the internal retrieval dataset."""

    if context.instrument.system != "windcube":
        raise UnsupportedScanTypeError(
            f"read_windcube_scan_files requires a WindCube context, got {context.instrument.system!r}"
        )

    if context.scan_type not in ("vad", "fixed_vad"):
        raise UnsupportedScanTypeError(
            f"read_windcube_scan_files requires 'vad' or 'fixed_vad', got {context.scan_type!r}"
        )

    if not files:
        raise ValueError("files must not be empty")

    sorted_files, _ = sort_scan_files(files, context.instrument.system)
    if context.scan_type == "fixed_vad":
        return _combine_fixed_windcube_level1(
            [path.read_bytes() for path in sorted_files],
            context,
            reader_settings,
            context.window.start,
            context.window.end,
        )
    return _combine_windcube_level1(
        [path.read_bytes() for path in sorted_files], context, reader_settings
    )


def read_windcube_scan_files_bytes(
    files: list[bytes],
    *,
    context: ProcessingContext,
    reader_settings: WindCubeLevel1ReaderSettings,
    data_from: datetime,
    data_to: datetime,
) -> xr.Dataset:
    """Read and normalize WindCube scan files into the internal retrieval dataset."""

    if not _supported_wind_scan(context):
        raise UnsupportedScanTypeError(
            f"unsupported scan type {context.scan_type!r} for {context.instrument.system}"
        )

    if not files:
        raise ValueError("files must not be empty")

    window = ProcessingWindow(data_from, data_to)
    if context.instrument.system == "windcube" and context.scan_type == "fixed_vad":
        return _combine_fixed_windcube_level1(
            files, context, reader_settings, window.start, window.end
        )
    if context.instrument.system == "windcube":
        return _combine_windcube_level1(files, context, reader_settings, window.start, window.end)

    return _combine_halo_level1(files, context, reader_settings, window.start, window.end)


def _supported_wind_scan(context: ProcessingContext) -> bool:
    return (
        context.scan_type == "vad"
        or (context.instrument.system == "halo" and context.scan_type == "dbs")
        or (context.instrument.system == "windcube" and context.scan_type == "fixed_vad")
    )


def _combine_fixed_windcube_level1(
    files: list[bytes],
    context: ProcessingContext,
    reader_settings: WindCubeLevel1ReaderSettings,
    data_from: datetime,
    data_to: datetime,
) -> xr.Dataset:
    datasets = [
        read_wcsradial_typed(
            content,
            instrument=context.instrument,
            settings=reader_settings,
            overlapping_gates=reader_settings.overlapping_gates,
        )
        for content in files
    ]
    readable = [dataset for dataset in datasets if dataset is not False]
    if not readable:
        raise ValueError("No readable WindCube input files")
    normalized = []
    for dataset in readable:
        units = dataset.time.attrs["units"]
        times = xr.coding.times.decode_cf_datetime(np.asarray(dataset.time.data), units)
        seconds = (
            np.asarray(times).astype("datetime64[ns]").astype(np.int64).astype(np.float64) / 1e9
        )
        normalized.append(dataset.assign_coords(time=("time", seconds)))
    ds = xr.concat(normalized, dim="time", data_vars="minimal", compat="override", coords="minimal")
    ds["nqv"].values = ((ds.dv.max() - ds.dv.min()).data / 2).astype("f4")
    ds["nqf"].values = (2 * ds.nqv.data / context.instrument.wavelength_m).astype("f4")
    ds["resv"].values = (2 * ds.nqv.data / reader_settings.fft_points).astype("f4")
    if (ds.delv == -999.0).all():
        ds = ds.drop_vars(["delv"])
    return _finalize_level1(ds, context, reader_settings, data_from, data_to)


def _combine_windcube_level1(
    files: list[bytes],
    context: ProcessingContext,
    reader_settings: WindCubeLevel1ReaderSettings,
    data_from: datetime | None = None,
    data_to: datetime | None = None,
) -> xr.Dataset:
    """Combine native WindCube files using typed settings."""
    datasets = [read_wc_type(content) for content in files]
    readable = [dataset for dataset in datasets if dataset is not False]
    if not readable:
        raise ValueError("No readable WindCube input files")
    ds = xr.concat(readable, dim="time", data_vars="minimal", compat="override", coords="minimal")
    ds["nqv"] = ((ds.radial_wind_speed.max() - ds.radial_wind_speed.min()).data / 2).astype("f4")
    ds["nqf"] = (2 * ds.nqv.data / context.instrument.wavelength_m).astype("f4")
    ds["resv"] = (2 * ds.nqv.data / reader_settings.fft_points).astype("f4")
    return _finalize_level1(ds, context, reader_settings, data_from, data_to)


def _combine_halo_level1(
    files: list[bytes],
    context: ProcessingContext,
    reader_settings: WindCubeLevel1ReaderSettings,
    data_from: datetime,
    data_to: datetime,
) -> xr.Dataset:
    if reader_settings.range_gate_length is None:
        raise ValueError("Halo reader requires a range gate length")
    settings = HaloReaderSettings(
        range_gate_length=reader_settings.range_gate_length,
        pulse_duration_s=reader_settings.pulse_duration_s,
        pulses_per_direction=reader_settings.pulses_per_direction,
        pulse_repetition_frequency_hz=reader_settings.pulse_repetition_frequency_hz,
        fft_points=reader_settings.fft_points,
        latitude_deg=context.instrument.latitude_deg,
        longitude_deg=context.instrument.longitude_deg,
        altitude_m=context.instrument.altitude_m,
        wavelength_m=context.instrument.wavelength_m,
        overlapping_gates=reader_settings.overlapping_gates,
        points_per_gate=reader_settings.points_per_gate,
    )
    ds = xr.concat(
        (read_halo_typed(content, settings) for content in files),
        dim="time",
        data_vars="minimal",
        coords="minimal",
    )
    ds["nqv"].values = ((ds.dv.max() - ds.dv.min()).data / 2).astype("f4")
    ds["nqf"].values = (2 * ds.nqv.data / context.instrument.wavelength_m).astype("f4")
    ds["resv"].values = (2 * ds.nqv.data / reader_settings.fft_points).astype("f4")
    if (ds.delv == -999.0).all():
        ds = ds.drop_vars(["delv"])
    return _finalize_level1(ds, context, reader_settings, data_from, data_to)


def _finalize_level1(
    ds: xr.Dataset,
    context: ProcessingContext,
    reader_settings: WindCubeLevel1ReaderSettings,
    data_from: datetime | None,
    data_to: datetime | None,
) -> xr.Dataset:

    if data_from is not None and data_to is not None:
        start = normalize_utc(data_from) - timedelta(minutes=context.retrieval.averaging_minutes)
        end = normalize_utc(data_to)
    elif data_from is not None or data_to is not None:
        raise ValueError("data_from and data_to must be provided together")
    else:
        window = ProcessingWindow(context.window.start, context.window.end)
        start = window.start.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)

    ds = ds.isel(time=np.where((ds.time >= start.timestamp()) & (ds.time <= end.timestamp()))[0])
    ds = add_global_metadata(ds, context)
    ds.attrs["conventions"] = context.product.conventions
    ds.attrs["history"] = (
        f"Processed by lidar_wind_toolbox {context.processing_version} "
        f"at {context.processed_at.astimezone(UTC).isoformat().replace('+00:00', 'Z')}"
    )
    ds.attrs["processing_configuration"] = json.dumps(
        {"retrieval": asdict(context.retrieval), "reader": asdict(reader_settings)},
        sort_keys=True,
        separators=(",", ":"),
    )
    ds.time.attrs["units"] = "seconds since 1970-01-01 00:00:00"
    ds.time.encoding["units"] = "seconds since 1970-01-01 00:00:00"
    return ds


def process_windcube_vad_files_daily(
    files: list[Path],
    *,
    context: ProcessingContext,
    reader_settings: WindCubeLevel1ReaderSettings,
) -> tuple[xr.Dataset, xr.Dataset]:
    """Read WindCube scan files and retrieve the corresponding Level-2 VAD product."""

    level1 = read_windcube_scan_files(
        files,
        context=context,
        reader_settings=reader_settings,
    )
    level2 = retrieve_windcube_vad(level1, context)
    return level1, level2


def process_windcube_vad_files(
    files: list[bytes],
    *,
    context: ProcessingContext,
    reader_settings: WindCubeLevel1ReaderSettings,
    data_from: datetime,
    data_to: datetime,
) -> tuple[xr.Dataset, xr.Dataset]:
    """Compatibility entry point for processing VAD file contents."""
    return process_vad_files(
        files,
        context=context,
        reader_settings=reader_settings,
        data_from=data_from,
        data_to=data_to,
    )


def process_vad_files(
    files: list[bytes],
    *,
    context: ProcessingContext,
    reader_settings: WindCubeLevel1ReaderSettings,
    data_from: datetime,
    data_to: datetime,
) -> tuple[xr.Dataset, xr.Dataset]:
    """Read Halo or WindCube file contents and retrieve their Level-2 VAD product."""

    window = ProcessingWindow(data_from, data_to)
    if (window.end - window.start).total_seconds() % (context.retrieval.averaging_minutes * 60):
        raise ValueError("processing window must be divisible by averaging_minutes")
    run_context = replace(context, window=window)

    level1 = read_windcube_scan_files_bytes(
        files,
        context=run_context,
        reader_settings=reader_settings,
        data_from=window.start,
        data_to=window.end,
    )
    level2 = retrieve_vad(level1, run_context, True, reader_settings)
    return level1, level2


def retrieve_windcube_vad(
    dataset: xr.Dataset,
    context: ProcessingContext,
    skip_window_validation: bool = False,
    reader_settings: WindCubeLevel1ReaderSettings | type[WindCubeLevel1ReaderSettings] = (
        WindCubeLevel1ReaderSettings
    ),
) -> xr.Dataset:
    """Compatibility entry point for VAD retrieval."""
    return retrieve_vad(dataset, context, skip_window_validation, reader_settings)


def retrieve_vad(
    dataset: xr.Dataset,
    context: ProcessingContext,
    skip_window_validation: bool = False,
    reader_settings: WindCubeLevel1ReaderSettings | type[WindCubeLevel1ReaderSettings] = (
        WindCubeLevel1ReaderSettings
    ),
) -> xr.Dataset:
    """Retrieve a Level-2 Halo or WindCube VAD product.

    This public API does not read or write files.
    """
    from lidar_wind_toolbox.domain.calculation import retrieve_array

    # if context.instrument.system != "windcube":
    #     raise UnsupportedScanTypeError(
    #         f"retrieve_windcube_vad requires a WindCube context, got {context.instrument.system!r}"
    #     )

    if not _supported_wind_scan(context):
        raise UnsupportedScanTypeError(
            f"unsupported scan type {context.scan_type!r} for {context.instrument.system}"
        )

    window = ProcessingWindow(context.window.start, context.window.end)
    if not skip_window_validation:
        _validate_daily_window(window)
    # Todo: make validation etc depending on instrument type or so
    # validate_normalized_windcube_level1(dataset)

    processing_start = window.start.replace(tzinfo=None)
    processing_end = window.end.replace(tzinfo=None)

    # Legacy code mutates its input dataset. Preserve the caller's dataset.
    retrieval_input = dataset.copy(deep=True)

    if "range_gate_length" not in retrieval_input.variables:
        if "range_bnds" in retrieval_input.variables:
            retrieval_input["range_gate_length"] = (
                (
                    retrieval_input["range_bnds"].isel(nv=1)
                    - retrieval_input["range_bnds"].isel(nv=0)
                )
                .mean()
                .astype(np.float32)
            )
        elif "range" in retrieval_input.variables and retrieval_input["range"].size > 1:
            dim_name = retrieval_input["range"].dims[0]
            retrieval_input["range_gate_length"] = (
                retrieval_input["range"].diff(dim_name).mean().astype(np.float32)
            )

    if context.instrument.system == "halo" or context.scan_type == "fixed_vad":
        if reader_settings.range_gate_length is None:
            raise ValueError("Halo and fixed WindCube retrieval require a range gate length")
        scan = halo_scan(retrieval_input, reader_settings.range_gate_length)
        method = RetrievalMethod.STANDARD_VAD
    else:
        scan = windcube_scan(retrieval_input)
        method = RetrievalMethod.WINDCUBE_DBS

    wind = retrieve_array(
        scan,
        _retrieval_parameters_from_settings(context.retrieval),
        processing_start,
        processing_end,
        method,
    )
    result = wind_result_to_xarray(
        wind,
        blindzone_gates=context.retrieval.blindzone_gates,
        include_snr=context.retrieval.use_experimental_retrieval,
        latitude=context.instrument.latitude_deg,
        longitude=context.instrument.longitude_deg,
        altitude=context.instrument.altitude_m,
        wavelength=context.instrument.wavelength_m,
    )
    result.attrs["conventions"] = context.product.conventions
    result = add_global_metadata(result, context)

    processed_at = context.processed_at.astimezone(UTC)
    result.attrs["history"] = (
        f"Processed by lidar_wind_toolbox {context.processing_version} "
        f"at {processed_at.isoformat().replace('+00:00', 'Z')}"
    )

    result.attrs["processing_configuration"] = json.dumps(
        asdict(context.retrieval),
        sort_keys=True,
        separators=(",", ":"),
    )

    return result


def _validate_daily_window(window: ProcessingWindow) -> None:
    start = window.start
    end = window.end

    if start.time() != time.min:
        raise ValueError("WindCube VAD daily retrieval requires a window starting at 00:00 UTC")

    if end != start + timedelta(days=1):
        raise ValueError("WindCube VAD daily retrieval requires a 24-hour UTC window")
