import os
from datetime import datetime
from pathlib import Path

import xarray as xr
from dateutil.tz import tzutc
from ncompare import compare

from lidar_wind_toolbox import (
    InstrumentMetadata,
    ProcessingContext,
    ProcessingWindow,
    ProductMetadata,
    WindCubeLevel1ReaderSettings,
    WindRetrievalSettings,
)
from lidar_wind_toolbox.main_proc import write_netcdf
from lidar_wind_toolbox.processing import process_windcube_vad_files

filename = "windCube_by_test.nc"
file_path = Path(__file__).parent.parent / "__testdata__" / "windcube" / "output" / filename


def test_level_1_to_level_2() -> None:

    start_time = datetime(2021, 3, 1, 0, 0, 0, tzinfo=tzutc())
    end_time = datetime(2021, 3, 1, 1, 0, 0, tzinfo=tzutc())

    files = read_test_level_1_files()
    context = ProcessingContext(
        window=ProcessingWindow(start=start_time, end=end_time),
        retrieval=WindRetrievalSettings(
            number_of_directions=24,
            averaging_minutes=30,
            consensus_range_mps=3,
            consensus_percentage=60,
            snr_threshold_db=0,
            minimum_radial_velocities=18,
            condition_number_threshold=1.6,
            r2_threshold=0.95,
            blindzone_gates=0,
            use_experimental_retrieval=False,
            azimuth_offset_deg=0,
            excluded_azimuths_deg=(),
            horizontal_directions=24,
            vertical_consensus_range_mps=2.0,
            vertical_consensus_percentage=30.0,
            vertical_snr_threshold_db=0,
        ),
        instrument=InstrumentMetadata(
            system="halo",
            instrument_type="Halo Photonics Stream Line XR",
            instrument_serial_number="44",
            latitude_deg=52.209833,
            longitude_deg=14.128655,
            altitude_m=104,
            wavelength_m=1.552e-6,
            instrument_id="LINWL",
            firmware_version="StreamLineXR v14-6",
            contact="info@dwd.de",
        ),
        product=ProductMetadata(
            title="",
            institution="",
            site_location="",
            source="ground based remote sensing",
            conventions="CF-1.8",
            data_policy="unrestricted use",
            comments="",
            wigos_station_id=None,
            wmo_id=None,
            principal_investigator=None,
            references=None,
            data_blocking_status=None,
        ),
        scan_type="vad",
        processing_version="04",
        processed_at=end_time,
    )
    reader_settings = WindCubeLevel1ReaderSettings(
        pulse_duration_s=3.84e-7,
        points_per_gate=16,
        range_gate_length=48,
        pulses_per_direction=30000,
        pulse_repetition_frequency_hz=10000,
        fft_points=1024,
        focus_m=65535,
    )
    data_from = start_time
    data_to = end_time

    expected_level_2_path = expected_level_2_file_path()

    level_1, level_2 = process_windcube_vad_files(
        files,
        context=context,
        reader_settings=reader_settings,
        data_from=data_from,
        data_to=data_to,
    )

    write_netcdf(level_2, file_path, {})

    total_number_of_differences = compare(
        file_path,
        expected_level_2_path,
        only_diffs=True,
        show_chunks=True,
        show_attributes=True,
    )


def test_assert_dataset_content() -> None:
    expected_level_2_path = expected_level_2_file_path()

    with open(expected_level_2_path, "rb") as f:
        expected_level_2_dataset = xr.open_dataset(f.read())
    with open(file_path, "rb") as f:
        created_level_2_dataset = xr.open_dataset(f.read())
    au = created_level_2_dataset["u"]
    bu = expected_level_2_dataset["u"]

    au.values - bu.values

    created_level_2_dataset, expected_level_2_dataset


def read_test_level_1_files() -> list[bytes]:
    file_path = Path(__file__).parent.parent / "__testdata__" / "streamline" / "input"
    filenames = os.listdir(file_path)
    filenames.sort()
    file_contents: list[bytes] = []

    for filename in filenames:
        with open(file_path / filename, "rb") as f:
            file_contents.append(f.read())

    return file_contents


def expected_level_2_file_path() -> Path:
    filename = "windCube_OUT_LEVEL2_sups_inst_VAD_1109_l2_wind_v00_20261025.nc"
    file_path = Path(__file__).parent.parent / "__testdata__" / "windcube" / "output" / filename

    return file_path
