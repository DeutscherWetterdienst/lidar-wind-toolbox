from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from lidar_wind_toolbox.models import (
    InstrumentMetadata,
    ProcessingContext,
    ProcessingWindow,
    ProductMetadata,
    WindCubeLevel1ReaderSettings,
    WindRetrievalSettings,
)
from lidar_wind_toolbox.processing import (
    process_windcube_vad_files_daily,
    read_windcube_scan_files,
    retrieve_windcube_vad,
)


def make_context(*, blindzone_gates: int = 0) -> ProcessingContext:
    return ProcessingContext(
        window=ProcessingWindow(
            start=datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
            end=datetime(2026, 1, 2, 0, 0, tzinfo=UTC),
        ),
        retrieval=WindRetrievalSettings(
            number_of_directions=4,
            averaging_minutes=30,
            consensus_range_mps=3,
            consensus_percentage=60,
            snr_threshold_db=0,
            minimum_radial_velocities=3,
            condition_number_threshold=10.0,
            r2_threshold=0.95,
            blindzone_gates=blindzone_gates,
        ),
        instrument=InstrumentMetadata(
            system="windcube",
            instrument_type="WindCube Scan",
            instrument_serial_number="test-001",
            latitude_deg=52.0,
            longitude_deg=14.0,
            altitude_m=100.0,
            wavelength_m=1.552e-6,
        ),
        product=ProductMetadata(
            title="Synthetic test product",
            institution="Test institution",
            site_location="Test site",
        ),
        scan_type="vad",
        processing_version="0.1.0",
        processed_at=datetime(2026, 1, 2, 12, 0, tzinfo=UTC),
    )


def make_reader_settings() -> WindCubeLevel1ReaderSettings:
    return WindCubeLevel1ReaderSettings(
        pulse_duration_s=4.01e-7,
        points_per_gate=10,
        pulses_per_direction=3000,
        pulse_repetition_frequency_hz=10000.0,
        fft_points=1024,
        focus_m=500.0,
    )


def native_windcube_level1_dataset() -> xr.Dataset:
    azimuth = np.repeat(np.arange(0.0, 360.0, 30.0), 2)
    time = 1_767_225_600.0 + np.arange(azimuth.size) * 5.0
    ranges = np.array([50.0, 100.0], dtype=np.float32)

    return xr.Dataset(
        data_vars={
            "radial_wind_speed": (
                ("time", "gate_index"),
                np.full((azimuth.size, ranges.size), 2.0, dtype=np.float32),
            ),
            "cnr": (
                ("time", "gate_index"),
                np.full((azimuth.size, ranges.size), 0.0, dtype=np.float32),
            ),
            "relative_beta": (
                ("time", "gate_index"),
                np.full((azimuth.size, ranges.size), 1e-7, dtype=np.float32),
            ),
            "doppler_spectrum_width": (
                ("time", "gate_index"),
                np.full((azimuth.size, ranges.size), 0.5, dtype=np.float32),
            ),
            "azimuth": (("time",), azimuth.astype(np.float32)),
            "elevation": (("time",), np.full(azimuth.size, 75.0, dtype=np.float32)),
            "range": (("gate_index",), ranges),
            "range_gate_length": ((), np.float32(50.0)),
        },
        coords={
            "time": time,
            "gate_index": np.arange(ranges.size),
        },
    )


@pytest.mark.parametrize("time_dependent", [False, True])
def test_windcube_scan_accepts_range_per_gate_or_per_time(time_dependent: bool) -> None:
    from lidar_wind_toolbox.retrieval.xarray_adapter import windcube_scan

    dataset = native_windcube_level1_dataset()
    if time_dependent:
        dataset["range"] = dataset["range"].broadcast_like(dataset["radial_wind_speed"])

    scan = windcube_scan(dataset)
    np.testing.assert_array_equal(scan.radial_range, [50.0, 100.0])
    np.testing.assert_allclose(
        scan.height_above_instrument, np.sin(np.deg2rad(75)) * np.array([50, 100]), rtol=1e-6
    )


def test_retrieve_windcube_vad_returns_level2_dataset() -> None:
    source = native_windcube_level1_dataset()
    original = source.copy(deep=True)

    result = retrieve_windcube_vad(source, make_context())

    assert set(result.data_vars) >= {
        "u",
        "v",
        "w",
        "wspeed",
        "wdir",
        "qwind",
        "cn",
        "nvrad",
        "r2",
    }

    assert result.attrs["processing_version"] == "0.1.0"
    assert result.attrs["processing_date"] == "2026-01-02T12:00:00Z"
    assert "File_Configuration" not in result.attrs
    assert "config" not in result.variables

    xr.testing.assert_identical(source, original)


@pytest.mark.parametrize("experimental", [False, True])
@pytest.mark.parametrize("blindzone_gates", [0, 1])
def test_typed_windcube_retrieval_matches_legacy_path(
    experimental: bool, blindzone_gates: int
) -> None:
    from dataclasses import replace

    from lidar_wind_toolbox.main_proc import process_dataset
    from lidar_wind_toolbox.metadata import add_global_metadata
    from lidar_wind_toolbox.retrieval.geometry import build_coordinate_matrix

    context = make_context(blindzone_gates=blindzone_gates)
    context = replace(
        context,
        retrieval=replace(
            context.retrieval,
            number_of_directions=5,
            minimum_radial_velocities=4,
            horizontal_directions=4,
            use_experimental_retrieval=experimental,
        ),
    )
    azimuth = np.tile([0.0, 90.0, 180.0, 270.0, 0.0], 8)
    elevation = np.tile([60.0, 60.0, 60.0, 60.0, 90.0], 8)
    velocity = build_coordinate_matrix(azimuth, elevation) @ np.array([3.0, 2.0, 0.0])
    radial = velocity[:, None] * np.array([1.0, 2.0])
    source = xr.Dataset(
        {
            "radial_wind_speed": (("time", "gate_index"), radial),
            "cnr": (("time", "gate_index"), np.zeros_like(radial)),
            "azimuth": ("time", azimuth),
            "elevation": ("time", elevation),
            "range": ("gate_index", [50.0, 100.0]),
            "range_gate_length": 50.0,
        },
        coords={"time": 1_767_225_600.0 + np.arange(azimuth.size) * 5},
    )
    config = _legacy_reference_config(context, number_of_gates=2, range_gate_length=None)
    reference = process_dataset(
        source.copy(deep=True),
        context.window.start.replace(tzinfo=None),
        context.window.end.replace(tzinfo=None),
        config,
    ).drop_vars("config")
    actual = retrieve_windcube_vad(source, context)
    assert (actual.qwind == 1).any()
    xr.testing.assert_equal(actual, reference)
    reference.attrs.pop("File_Configuration")
    reference = add_global_metadata(reference, context)
    for key, value in reference.attrs.items():
        if key != "history":
            assert actual.attrs[key] == value


def test_typed_retrieval_parameters_match_legacy_mapping() -> None:
    from dataclasses import replace

    from lidar_wind_toolbox.domain.models import RetrievalParameters
    from lidar_wind_toolbox.processing import _retrieval_parameters_from_settings

    context = make_context(blindzone_gates=1)
    context = replace(
        context,
        retrieval=replace(
            context.retrieval,
            azimuth_offset_deg=20.0,
            excluded_azimuths_deg=(10.0, 20.0),
            horizontal_directions=4,
            vertical_consensus_range_mps=1.2,
            vertical_consensus_percentage=40,
            vertical_snr_threshold_db=-10,
        ),
    )
    legacy = _legacy_reference_config(context, number_of_gates=2, range_gate_length=None)
    assert _retrieval_parameters_from_settings(context.retrieval) == (
        RetrievalParameters.from_legacy_config(legacy, gates=2)
    )


def test_read_windcube_scan_files_uses_explicit_reader_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class DummyPath:
        def read_bytes(self) -> bytes:
            return b"dummy"

    expected_dataset = native_windcube_level1_dataset()

    def fake_sort_scan_files(files: list[Path], inst_type: str):
        captured["files"] = files
        captured["inst_type"] = inst_type
        return [DummyPath()], []

    def fake_combine(
        file_contents: list[bytes],
        context: ProcessingContext,
        reader_settings: WindCubeLevel1ReaderSettings,
    ) -> xr.Dataset:
        captured["file_contents"] = file_contents
        captured["context"] = context
        captured["reader_settings"] = reader_settings
        return expected_dataset

    monkeypatch.setattr(
        "lidar_wind_toolbox.processing.sort_scan_files",
        fake_sort_scan_files,
    )
    monkeypatch.setattr(
        "lidar_wind_toolbox.processing._combine_windcube_level1",
        fake_combine,
    )

    files = [Path("a.nc"), Path("b.nc")]
    context = make_context()
    reader_settings = make_reader_settings()

    result = read_windcube_scan_files(
        files,
        context=context,
        reader_settings=reader_settings,
    )

    assert result is expected_dataset
    assert captured["files"] == files
    assert captured["inst_type"] == "windcube"
    assert captured["file_contents"] == [b"dummy"]
    assert captured["context"] == context
    assert captured["reader_settings"] == reader_settings


def test_typed_windcube_reader_matches_legacy_data() -> None:
    from dataclasses import replace

    from lidar_wind_toolbox.domain.merging.level_1 import combine_lvl1_to_ds
    from lidar_wind_toolbox.processing import _combine_windcube_level1

    start = datetime(2026, 10, 25, 0, 0, tzinfo=UTC)
    end = datetime(2026, 10, 25, 1, 0, tzinfo=UTC)
    context = replace(make_context(), window=ProcessingWindow(start=start, end=end))
    reader_settings = make_reader_settings()
    input_dir = Path(__file__).parent / "data" / "windcube" / "input"
    contents = [path.read_bytes() for path in sorted(input_dir.glob("*.nc"))[:3]]
    reference = combine_lvl1_to_ds(
        contents,
        _legacy_reader_reference_config(context=context, reader_settings=reader_settings),
        start,
        end,
        start.replace(tzinfo=None),
    )
    actual = _combine_windcube_level1(contents, context, reader_settings, start, end)
    xr.testing.assert_equal(actual, reference)
    assert "File_Configuration" not in actual.attrs
    assert "processing_configuration" in actual.attrs


def test_fixed_windcube_processing_uses_relative_time_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace
    from datetime import timedelta

    from lidar_wind_toolbox.processing import process_vad_files
    from lidar_wind_toolbox.retrieval.geometry import build_coordinate_matrix

    start = datetime(2024, 7, 20, tzinfo=UTC)
    end = start + timedelta(minutes=30)
    context = replace(make_context(), window=ProcessingWindow(start, end), scan_type="fixed_vad")
    settings = replace(make_reader_settings(), range_gate_length=50)
    azimuth = np.tile([0.0, 90.0, 180.0, 270.0], 4)
    elevation = np.full(azimuth.shape, 60.0)
    radial = (build_coordinate_matrix(azimuth, elevation) @ np.array([3.0, 2.0, 0.0]))[:, None]
    source = xr.Dataset(
        {
            "dv": (("time", "range"), radial),
            "intensity": (("time", "range"), np.full(radial.shape, 2.0)),
            "beta": (("time", "range"), np.full(radial.shape, 1e-6)),
            "delv": (("time", "range"), np.full(radial.shape, 0.5)),
            "azi": ("time", azimuth),
            "zenith": ("time", 90 - elevation),
            "range_bnds": (("range", "nv"), [[25.0, 75.0]]),
            "nqv": 10.0,
            "nqf": 10.0,
            "resv": 1.0,
            "prf": 10000.0,
            "nsmpl": 10.0,
        },
        coords={
            "time": (
                "time",
                np.arange(len(azimuth)) * 5,
                {"units": "seconds since 2024-07-20 00:00:00"},
            ),
            "range": [50.0],
        },
    )
    monkeypatch.setattr(
        "lidar_wind_toolbox.processing.read_wcsradial_typed",
        lambda *args, **kwargs: source.copy(deep=True),
    )
    level1, level2 = process_vad_files(
        [b"synthetic"], context=context, reader_settings=settings, data_from=start, data_to=end
    )
    assert level1.time.values[0] == start.timestamp()
    assert level2.time.values[0] == end.timestamp()
    np.testing.assert_allclose(
        [level2.u.item(), level2.v.item(), level2.w.item()], [3, 2, 0], atol=1e-4
    )
    assert level2.qwind.item() == 1


def test_typed_halo_reader_matches_legacy_data() -> None:
    from dataclasses import replace

    from lidar_wind_toolbox.domain.merging.level_1 import combine_lvl1_to_ds
    from lidar_wind_toolbox.processing import _combine_halo_level1

    start = datetime(2021, 3, 1, 0, 0, tzinfo=UTC)
    end = datetime(2021, 3, 1, 1, 0, tzinfo=UTC)
    context = make_context()
    context = replace(
        context,
        window=ProcessingWindow(start=start, end=end),
        instrument=replace(context.instrument, system="halo"),
    )
    reader_settings = replace(make_reader_settings(), range_gate_length=48)
    input_dir = Path(__file__).parent / "data" / "streamline" / "input"
    contents = [sorted(input_dir.glob("*.hpl"))[0].read_bytes()]
    reference = combine_lvl1_to_ds(
        contents,
        _legacy_reader_reference_config(context=context, reader_settings=reader_settings),
        start,
        end,
        start.replace(tzinfo=None),
    )
    actual = _combine_halo_level1(contents, context, reader_settings, start, end)
    xr.testing.assert_equal(actual, reference)
    assert "File_Configuration" not in actual.attrs
    assert "processing_configuration" in actual.attrs


def test_process_windcube_vad_files_daily_returns_level1_and_level2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    level1 = native_windcube_level1_dataset()
    level2 = xr.Dataset(
        data_vars={
            "wspeed": (("time", "height"), np.array([[1.0]], dtype=np.float32)),
        },
        coords={
            "time": np.array([1.0], dtype=np.float64),
            "height": np.array([50.0], dtype=np.float32),
        },
    )

    def fake_read(
        files: list[Path],
        *,
        context: ProcessingContext,
        reader_settings: WindCubeLevel1ReaderSettings,
    ) -> xr.Dataset:
        assert files == [Path("one.nc"), Path("two.nc")]
        assert context == make_context()
        assert reader_settings == make_reader_settings()
        return level1

    def fake_retrieve(dataset: xr.Dataset, context: ProcessingContext) -> xr.Dataset:
        assert dataset is level1
        assert context == make_context()
        return level2

    monkeypatch.setattr("lidar_wind_toolbox.processing.read_windcube_scan_files", fake_read)
    monkeypatch.setattr("lidar_wind_toolbox.processing.retrieve_windcube_vad", fake_retrieve)

    result_level1, result_level2 = process_windcube_vad_files_daily(
        [Path("one.nc"), Path("two.nc")],
        context=make_context(),
        reader_settings=make_reader_settings(),
    )

    assert result_level1 is level1
    assert result_level2 is level2


def test_typed_retrieval_passes_experimental_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    context = make_context()
    context = replace(
        context,
        retrieval=replace(
            context.retrieval,
            use_experimental_retrieval=True,
            azimuth_offset_deg=20.0,
            excluded_azimuths_deg=(110.0,),
            horizontal_directions=4,
            vertical_consensus_range_mps=0.5,
            vertical_consensus_percentage=60.0,
            vertical_snr_threshold_db=-20.0,
        ),
    )
    from lidar_wind_toolbox.domain.calculation import retrieve_array

    captured = []

    def capture_parameters(scan, parameters, start, end, method):
        captured.append(parameters)
        return retrieve_array(scan, parameters, start, end, method)

    monkeypatch.setattr("lidar_wind_toolbox.domain.calculation.retrieve_array", capture_parameters)
    retrieve_windcube_vad(native_windcube_level1_dataset(), context)
    assert len(captured) == 1
    assert captured[0].azimuth_offset_degree == 20.0
    assert captured[0].excluded_azimuths_degree == (110.0,)
    assert captured[0].horizontal_directions == 4
    assert captured[0].vertical_consensus_range_mps == 0.5
    assert captured[0].vertical_consensus_percentage == 60
    assert captured[0].vertical_snr_threshold_db == -20


@pytest.mark.parametrize("experimental", [False, True])
def test_typed_retrieval_uses_original_by_default(experimental: bool) -> None:
    from dataclasses import replace

    context = make_context()
    context = replace(
        context,
        retrieval=replace(context.retrieval, use_experimental_retrieval=experimental),
    )
    result = retrieve_windcube_vad(native_windcube_level1_dataset(), context)
    for name in ("snr", "snr_min", "snr_max"):
        assert (name in result) is experimental


def _legacy_reference_config(
    context: ProcessingContext,
    *,
    number_of_gates: int,
    range_gate_length: int | None,
) -> dict[str, str]:
    """Recreate the former translation for comparison with legacy retrieval."""

    def _fmt(val: float | int) -> str:
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        return str(val)

    return {
        "SYSTEM": context.instrument.system,
        "SYSTEM_ID": context.instrument.instrument_serial_number,
        "SYSTEM_LATITUDE": str(context.instrument.latitude_deg),
        "SYSTEM_LONGITUDE": str(context.instrument.longitude_deg),
        "SYSTEM_ALTITUDE": str(context.instrument.altitude_m),
        "SYSTEM_WAVELENGTH": str(context.instrument.wavelength_m),
        "SCAN_TYPE": context.scan_type,
        "NUMBER_OF_DIRECTIONS": str(context.retrieval.number_of_directions),
        "NUMBER_OF_GATES": str(number_of_gates),
        "AVG_MIN": str(context.retrieval.averaging_minutes),
        "CN_THRESHOLD": _fmt(context.retrieval.condition_number_threshold),
        "CNS_RANGE": _fmt(context.retrieval.consensus_range_mps),
        "CNS_PERCENTAGE": _fmt(context.retrieval.consensus_percentage),
        "RANGE_GATE_LENGTH": str(range_gate_length),
        "SNR_THRESHOLD": _fmt(context.retrieval.snr_threshold_db),
        "N_VRAD_THRESHOLD": str(context.retrieval.minimum_radial_velocities),
        "R2_THRESHOLD": str(context.retrieval.r2_threshold),
        "BLINDZONE_GATES": str(context.retrieval.blindzone_gates),
        "EXPERIMENTAL_WIND_RETRIEVAL": str(int(context.retrieval.use_experimental_retrieval)),
        "AZIMUTH_OFFSET": str(context.retrieval.azimuth_offset_deg),
        "EX_AZI": ",".join(str(value) for value in context.retrieval.excluded_azimuths_deg),
        **(
            {"N_HORI_DIRECTIONS": str(context.retrieval.horizontal_directions)}
            if context.retrieval.horizontal_directions is not None
            else {}
        ),
        "CNS_RANGE_VERTICAL": _fmt(context.retrieval.vertical_consensus_range_mps),
        "CNS_PERCENTAGE_VERTICAL": _fmt(context.retrieval.vertical_consensus_percentage),
        "SNR_THRESHOLD_VERTICAL": _fmt(context.retrieval.vertical_snr_threshold_db),
        "VERSION": context.processing_version,
        "NC_TITLE": context.product.title,
        "NC_INSTITUTION": context.product.institution,
        "NC_SITE_LOCATION": context.product.site_location,
        "NC_SOURCE": context.product.source,
        "NC_INSTRUMENT_TYPE": context.instrument.instrument_type,
        "NC_INSTRUMENT_MODE": context.scan_type,
        "NC_INSTRUMENT_CONTACT": context.instrument.contact or "N/A",
        "NC_INSTRUMENT_ID": context.instrument.instrument_id or "N/A",
        "NC_INSTRUMENT_SERIAL_NUMBER": context.instrument.instrument_serial_number,
        "NC_INSTRUMENT_FIRMWARE_VERSION": context.instrument.firmware_version or "N/A",
        "NC_CONVENTIONS": context.product.conventions,
        "NC_DATA_POLICY": context.product.data_policy,
        "NC_COMMENTS": context.product.comments,
        "NC_HISTORY": "Processed by lidar_wind_toolbox",
        "NC_WIGOS_STATION_ID": context.product.wigos_station_id or "N/A",
        "NC_WMO_ID": context.product.wmo_id or "N/A",
        "NC_PI_ID": context.product.principal_investigator or "N/A",
    }


def _legacy_reader_reference_config(
    *,
    context: ProcessingContext,
    reader_settings: WindCubeLevel1ReaderSettings,
) -> dict[str, str]:
    """Translate typed reader settings for the legacy Level-1 normalization path."""

    return {
        "SYSTEM": context.instrument.system,
        "SYSTEM_ID": context.instrument.instrument_serial_number,
        "SYSTEM_LATITUDE": str(context.instrument.latitude_deg),
        "SYSTEM_LONGITUDE": str(context.instrument.longitude_deg),
        "SYSTEM_ALTITUDE": str(context.instrument.altitude_m),
        "SYSTEM_WAVELENGTH": str(context.instrument.wavelength_m),
        "RANGE_GATE_LENGTH": str(reader_settings.range_gate_length),
        "SCAN_TYPE": context.scan_type,
        "VERSION": context.processing_version,
        "PULS_DURATION": str(reader_settings.pulse_duration_s),
        "NUMBER_OF_GATE_POINTS": str(reader_settings.points_per_gate),
        "PULSES_PER_DIRECTION": str(reader_settings.pulses_per_direction),
        "PULS_REPETITION_FREQ": str(reader_settings.pulse_repetition_frequency_hz),
        "FFT_POINTS": str(reader_settings.fft_points),
        "FOCUS": str(reader_settings.focus_m) if reader_settings.focus_m is not None else "0",
        "AVG_MIN": str(context.retrieval.averaging_minutes),
        "NC_TITLE": context.product.title,
        "NC_INSTITUTION": context.product.institution,
        "NC_SITE_LOCATION": context.product.site_location,
        "NC_SOURCE": context.product.source,
        "NC_INSTRUMENT_TYPE": context.instrument.instrument_type,
        "NC_INSTRUMENT_MODE": context.scan_type,
        "NC_INSTRUMENT_CONTACT": context.instrument.contact or "N/A",
        "NC_INSTRUMENT_ID": context.instrument.instrument_id or "N/A",
        "NC_INSTRUMENT_SERIAL_NUMBER": context.instrument.instrument_serial_number,
        "NC_INSTRUMENT_FIRMWARE_VERSION": context.instrument.firmware_version or "N/A",
        "NC_CONVENTIONS": context.product.conventions,
        "NC_DATA_POLICY": context.product.data_policy,
        "NC_COMMENTS": context.product.comments,
        "NC_HISTORY": "Processed by lidar_wind_toolbox",
        "NC_WIGOS_STATION_ID": context.product.wigos_station_id or "N/A",
        "NC_WMO_ID": context.product.wmo_id or "N/A",
        "NC_PI_ID": context.product.principal_investigator or "N/A",
    }


def test_process_vad_files_normalizes_window_without_mutating_context(monkeypatch) -> None:
    from datetime import timedelta, timezone

    from lidar_wind_toolbox.processing import process_vad_files

    context = make_context()
    original_start, original_end = context.window.start, context.window.end
    reader = make_reader_settings()
    offset = timezone(timedelta(hours=2))
    start = datetime(2026, 1, 1, 2, 0, tzinfo=offset)
    end = datetime(2026, 1, 1, 2, 30, tzinfo=offset)
    level1, level2 = xr.Dataset(), xr.Dataset()
    captured = {}

    def fake_read(files, *, context, reader_settings, data_from, data_to):
        captured.update(context=context, data_from=data_from, data_to=data_to)
        return level1

    def fake_retrieve(dataset, run_context, skip_window_validation, reader_settings):
        assert dataset is level1
        assert run_context is captured["context"]
        assert skip_window_validation
        return level2

    monkeypatch.setattr("lidar_wind_toolbox.processing.read_windcube_scan_files_bytes", fake_read)
    monkeypatch.setattr("lidar_wind_toolbox.processing.retrieve_vad", fake_retrieve)
    actual = process_vad_files(
        [b"input"], context=context, reader_settings=reader, data_from=start, data_to=end
    )
    assert actual == (level1, level2)
    assert context.window.start == original_start
    assert context.window.end == original_end
    assert captured["context"] is not context
    assert captured["data_from"] == datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    assert captured["data_to"] == datetime(2026, 1, 1, 0, 30, tzinfo=UTC)
    assert captured["context"].window.start == captured["data_from"]
    assert captured["context"].window.end == captured["data_to"]


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (datetime(2026, 1, 1), datetime(2026, 1, 1, 0, 30)),
        (datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)),
        (datetime(2026, 1, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)),
        (datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, 0, 30, 1, tzinfo=UTC)),
    ],
)
def test_process_vad_files_rejects_invalid_window_before_reading(monkeypatch, start, end) -> None:
    from lidar_wind_toolbox.processing import process_vad_files

    context = make_context()
    original_start, original_end = context.window.start, context.window.end

    def fail_if_read(*args, **kwargs):
        pytest.fail("invalid windows must be rejected before reading data")

    monkeypatch.setattr(
        "lidar_wind_toolbox.processing.read_windcube_scan_files_bytes", fail_if_read
    )
    with pytest.raises(ValueError):
        process_vad_files(
            [b"input"],
            context=context,
            reader_settings=make_reader_settings(),
            data_from=start,
            data_to=end,
        )
    assert context.window.start == original_start
    assert context.window.end == original_end


def test_level1_lookback_uses_elapsed_time_across_dst_fallback() -> None:
    from dataclasses import replace
    from zoneinfo import ZoneInfo

    from lidar_wind_toolbox.processing import _finalize_level1

    london = ZoneInfo("Europe/London")
    start = datetime(2024, 10, 27, 1, 10, tzinfo=london, fold=1)
    end = datetime(2024, 10, 27, 1, 20, tzinfo=london, fold=1)
    context = replace(make_context(), window=ProcessingWindow(start, end))
    sample_times = [
        datetime(2024, 10, 27, 0, 39, tzinfo=UTC),
        datetime(2024, 10, 27, 0, 40, tzinfo=UTC),
        datetime(2024, 10, 27, 1, 20, tzinfo=UTC),
        datetime(2024, 10, 27, 1, 21, tzinfo=UTC),
    ]
    dataset = xr.Dataset(coords={"time": [value.timestamp() for value in sample_times]})

    result = _finalize_level1(dataset, context, make_reader_settings(), start, end)

    np.testing.assert_array_equal(result.time.values, [v.timestamp() for v in sample_times[1:3]])


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (datetime(2026, 1, 1), datetime(2026, 1, 2, tzinfo=UTC)),
        (datetime(2026, 1, 2, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)),
    ],
)
def test_retrieve_vad_rejects_mutated_invalid_context_window(start, end) -> None:
    from lidar_wind_toolbox.processing import retrieve_vad

    context = make_context()
    context.window.start = start
    context.window.end = end
    with pytest.raises(ValueError):
        retrieve_vad(xr.Dataset(), context, skip_window_validation=True)
