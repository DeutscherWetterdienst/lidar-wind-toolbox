from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import xarray as xr

from lidar_wind_toolbox.typed_command_line import load_settings, main

EXAMPLE = Path(__file__).parents[1] / "examples" / "windcube_vad.toml"
INPUT = Path(__file__).parent / "data" / "windcube" / "input"
HALO_EXAMPLE = Path(__file__).parents[1] / "examples" / "halo_vad.toml"
HALO_INPUT = Path(__file__).parent / "data" / "streamline" / "input"


def test_load_settings_builds_typed_utc_context() -> None:
    context, reader = load_settings(EXAMPLE, date(2026, 10, 25))
    assert context.window.start == datetime(2026, 10, 25, tzinfo=UTC)
    assert context.window.end == datetime(2026, 10, 26, tzinfo=UTC)
    assert context.instrument.system == "windcube"
    assert context.retrieval.number_of_directions == 12
    assert reader.fft_points == 1024


def test_load_settings_rejects_unknown_format(tmp_path: Path) -> None:
    config = tmp_path / "settings.toml"
    config.write_text("format_version = 2\n")
    with pytest.raises(ValueError, match="format_version"):
        load_settings(config, date(2026, 10, 25))


@pytest.mark.parametrize(
    ("example", "scan_type"),
    [(HALO_EXAMPLE, "dbs"), (EXAMPLE, "fixed_vad"), (EXAMPLE, "dbs"), (EXAMPLE, "ppi")],
)
def test_load_settings_selects_supported_scan_types(
    tmp_path: Path, example: Path, scan_type: str
) -> None:
    config = tmp_path / "settings.toml"
    config.write_text(f'scan_type = "{scan_type}"\n' + example.read_text())
    context, _ = load_settings(config, date(2026, 10, 25))
    assert context.scan_type == scan_type


def test_load_settings_rejects_unsupported_instrument_scan(tmp_path: Path) -> None:
    config = tmp_path / "settings.toml"
    config.write_text('scan_type = "fixed_vad"\n' + HALO_EXAMPLE.read_text())
    with pytest.raises(ValueError, match="unsupported scan_type"):
        load_settings(config, date(2026, 10, 25))


def test_cli_processes_native_files(tmp_path: Path) -> None:
    output = tmp_path / "wind.nc"
    level1_output = tmp_path / "radial.nc"
    files = sorted(INPUT.glob("*.nc"))[:3]
    assert len(files) == 3
    main(
        [
            "--config",
            str(EXAMPLE),
            "--date",
            "2026-10-25",
            "--output",
            str(output),
            "--level1-output",
            str(level1_output),
            *(str(path) for path in files),
        ]
    )
    with xr.open_dataset(output) as level2, xr.open_dataset(level1_output) as level1:
        assert "u" in level2
        assert level2.sizes["time"] == 144
        assert level1.sizes["time"] > 0
        assert "File_Configuration" not in level1.attrs
        assert level2.attrs["processing_version"] == "0.1.0"


def test_cli_processes_halo_file(tmp_path: Path) -> None:
    output = tmp_path / "wind.nc"
    file = sorted(HALO_INPUT.glob("*.hpl"))[0]
    main(
        [
            "--config",
            str(HALO_EXAMPLE),
            "--date",
            "2021-03-01",
            "--output",
            str(output),
            str(file),
        ]
    )
    with xr.open_dataset(output) as level2:
        assert "u" in level2
        assert level2.sizes["time"] == 48
