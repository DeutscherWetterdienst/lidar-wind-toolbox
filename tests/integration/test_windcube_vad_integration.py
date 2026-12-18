import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from dateutil.tz import tzutc

from lidar_wind_toolbox import (
    InstrumentMetadata,
    ProcessingContext,
    ProcessingWindow,
    ProductMetadata,
    WindCubeLevel1ReaderSettings,
    WindRetrievalSettings,
    process_vad_files,
)
from lidar_wind_toolbox.io_functions import write_dataset


@pytest.fixture(scope="module")
def produced_level_2(tmp_path_factory: pytest.TempPathFactory) -> Path:
    start_time = datetime(2026, 10, 25, 1, 0, 0, tzinfo=tzutc())
    end_time = datetime(2026, 10, 25, 2, 0, 0, tzinfo=tzutc())

    files = read_test_level_1_files()
    context = ProcessingContext(
        window=ProcessingWindow(start=start_time, end=end_time),
        retrieval=WindRetrievalSettings(
            number_of_directions=12,
            averaging_minutes=10,
            consensus_range_mps=3,
            consensus_percentage=60,
            snr_threshold_db=0,
            minimum_radial_velocities=11,
            condition_number_threshold=1.4,
            r2_threshold=0.975,
            blindzone_gates=0,
            use_experimental_retrieval=False,
            azimuth_offset_deg=0,
            excluded_azimuths_deg=(),
            horizontal_directions=12,
            vertical_consensus_range_mps=2.0,
            vertical_consensus_percentage=30.0,
            vertical_snr_threshold_db=0,
        ),
        instrument=InstrumentMetadata(
            system="windcube",
            instrument_type="windcube 100s",
            instrument_serial_number="1109",
            latitude_deg=53.649755,
            longitude_deg=10.110695,
            altitude_m=34,
            wavelength_m=1.545e-6,
            instrument_id="id_tbd",
            firmware_version="24.b",
            contact="tbd",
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
        processing_version="00",
        processed_at=end_time,
    )
    reader_settings = WindCubeLevel1ReaderSettings(
        pulse_duration_s=3.00e-7,
        points_per_gate=16,
        pulses_per_direction=30000,
        pulse_repetition_frequency_hz=10000,
        fft_points=1024,
        focus_m=65535,
    )
    data_from = start_time
    data_to = end_time

    _, level_2 = process_vad_files(
        files,
        context=context,
        reader_settings=reader_settings,
        data_from=data_from,
        data_to=data_to,
    )

    file_path = tmp_path_factory.mktemp("integration") / "level2.nc"
    write_dataset(level_2, file_path)
    return file_path


def test_level_1_to_level_2(produced_level_2: Path) -> None:
    with (
        xr.open_dataset(produced_level_2) as actual,
        xr.open_dataset(expected_level_2_file_path()) as reference,
    ):
        np.testing.assert_allclose(actual.height.values, reference.height.values, rtol=1e-6)
        bounds = actual.height_bnds.values
        assert np.all(bounds[:, 0] < actual.height.values)
        assert np.all(actual.height.values < bounds[:, 1])
        for name in ("u", "v", "w", "wspeed", "qwind"):
            assert actual[name].dims == reference[name].dims == ("time", "height")
        assert actual.sizes["time"] > 0


def test_assert_dataset_content(produced_level_2: Path) -> None:
    with (
        xr.open_dataset(produced_level_2) as actual,
        xr.open_dataset(expected_level_2_file_path()) as reference,
    ):
        # Legacy output timestamps mark the last observation; current output uses bin edges.
        reference = reference.sel(
            time=actual.time, method="nearest", tolerance=np.timedelta64(5, "m")
        )
        assert np.unique(reference.time.values).size == actual.sizes["time"]
        for name in ("u", "v", "w", "wspeed"):
            expected = reference[name].values
            observed = actual[name].values
            valid = np.isfinite(expected)
            assert valid.any(), f"no valid reference values for {name}"
            assert np.isfinite(observed[valid]).all()
            np.testing.assert_allclose(observed[valid], expected[valid], rtol=1e-6, atol=1e-5)


def test_quality_flags_and_condition_numbers_match_reference(produced_level_2: Path) -> None:
    with (
        xr.open_dataset(produced_level_2) as actual,
        xr.open_dataset(expected_level_2_file_path()) as source,
    ):
        reference = source.sel(time=actual.time, method="nearest", tolerance=np.timedelta64(5, "m"))
        assert np.unique(reference.time.values).size == actual.sizes["time"]
        np.testing.assert_allclose(actual.height, reference.height, rtol=1e-6)
        np.testing.assert_array_equal(actual.qwind.values, reference.qwind.values)
        valid = np.isfinite(reference.cn.values)
        assert valid.any()
        np.testing.assert_allclose(actual.cn.values[valid], reference.cn.values[valid], atol=1e-6)


def read_test_level_1_files() -> list[bytes]:
    file_path = Path(__file__).parent.parent / "data" / "windcube" / "input"
    filenames = os.listdir(file_path)
    filenames.sort()
    file_contents: list[bytes] = []

    for filename in filenames:
        with open(file_path / filename, "rb") as f:
            file_contents.append(f.read())

    return file_contents


def expected_level_2_file_path() -> Path:
    filename = "windCube_OUT_LEVEL2_sups_inst_VAD_1109_l2_wind_v00_20261025.nc"
    file_path = Path(__file__).parent.parent / "data" / "windcube" / "output" / filename

    return file_path
