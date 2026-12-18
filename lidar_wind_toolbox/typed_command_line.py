"""Command-line entry point for the typed VAD workflow."""

import argparse
import tomllib
from datetime import UTC, date, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

from lidar_wind_toolbox.io_functions import write_dataset
from lidar_wind_toolbox.models import (
    InstrumentMetadata,
    ProcessingContext,
    ProcessingWindow,
    ProductMetadata,
    ScanType,
    WindCubeLevel1ReaderSettings,
    WindRetrievalSettings,
)
from lidar_wind_toolbox.processing import process_vad_files, process_windcube_vad_files_daily


def load_settings(path: Path, day: date) -> tuple[ProcessingContext, WindCubeLevel1ReaderSettings]:
    """Load versioned TOML settings for one UTC processing day."""
    with path.open("rb") as file:
        settings: dict[str, Any] = tomllib.load(file)
    if settings.get("format_version") != 1:
        raise ValueError("format_version must be 1")
    processing_version = settings["processing_version"]
    if not isinstance(processing_version, str) or not processing_version:
        raise ValueError("processing_version must be a non-empty string")
    retrieval = dict(settings["retrieval"])
    if "excluded_azimuths_deg" in retrieval:
        retrieval["excluded_azimuths_deg"] = tuple(retrieval["excluded_azimuths_deg"])
    instrument = InstrumentMetadata(**settings["instrument"])
    if instrument.system not in ("windcube", "halo"):
        raise ValueError("instrument.system must be 'windcube' or 'halo'")
    scan_type = settings.get("scan_type", "vad")
    supported = (
        {"vad", "vad_TP", "dbs"}
        if instrument.system == "halo"
        else {"vad", "vad_TP", "dbs", "ppi", "fixed_vad"}
    )
    if scan_type not in supported:
        raise ValueError(f"unsupported scan_type {scan_type!r} for {instrument.system}")
    context = ProcessingContext(
        window=ProcessingWindow.for_utc_day(day),
        retrieval=WindRetrievalSettings(**retrieval),
        instrument=instrument,
        product=ProductMetadata(**settings["product"]),
        scan_type=cast(ScanType, scan_type),
        processing_version=processing_version,
        processed_at=datetime.now(UTC),
    )
    return context, WindCubeLevel1ReaderSettings(**settings["reader"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Process WindCube or Halo wind scan files for one UTC day"
    )
    parser.add_argument("--version", action="version", version=version("lidar_wind_toolbox"))
    parser.add_argument("--config", required=True, type=Path, help="versioned TOML settings")
    parser.add_argument(
        "--date", required=True, type=date.fromisoformat, help="UTC day (YYYY-MM-DD)"
    )
    parser.add_argument("--output", required=True, type=Path, help="Level-2 NetCDF path")
    parser.add_argument("--level1-output", type=Path, help="optional Level-1 NetCDF path")
    parser.add_argument("files", nargs="+", type=Path, help="native lidar input files")
    args = parser.parse_args(argv)
    try:
        context, reader_settings = load_settings(args.config, args.date)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"invalid settings: {exc}")
    if context.instrument.system == "windcube":
        level1, level2 = process_windcube_vad_files_daily(
            args.files, context=context, reader_settings=reader_settings
        )
    else:
        level1, level2 = process_vad_files(
            [path.read_bytes() for path in sorted(set(args.files))],
            context=context,
            reader_settings=reader_settings,
            data_from=context.window.start,
            data_to=context.window.end,
        )
    if args.level1_output is not None:
        write_dataset(level1, args.level1_output)
    write_dataset(level2, args.output)
