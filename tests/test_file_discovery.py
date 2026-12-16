from datetime import datetime
from pathlib import Path

import pytest

from lidar_wind_toolbox.readers.file_discovery import sort_scan_files


@pytest.mark.parametrize(
    ("system", "names"),
    [
        ("halo", ["User5_44_20210301_003001.hpl", "User5_44_20210301_000024.hpl"]),
        (
            "windcube",
            ["WCS001109_2026-10-25_01-55-25_vad.nc", "WCS001109_2026-10-25_00-05-27_vad.nc"],
        ),
    ],
)
def test_sort_scan_files_deduplicates_and_sorts(system: str, names: list[str]) -> None:
    paths = [Path(name) for name in names]
    actual, times = sort_scan_files([*paths, paths[0]], system)
    assert actual == paths[::-1]
    assert list(times) == sorted(times)
    assert all(isinstance(value, datetime) for value in times)


def test_sort_scan_files_rejects_unknown_instrument() -> None:
    with pytest.raises(ValueError, match="allowed values"):
        sort_scan_files([], "unknown")
