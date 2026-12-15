"""Exercise a recent-data processing window with native WindCube files."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import xarray as xr

from lidar_wind_toolbox import ProcessingWindow, process_vad_files
from lidar_wind_toolbox.typed_command_line import load_settings


def test_process_recent_windcube_window() -> None:
    root = Path(__file__).parents[2]
    end = datetime(2026, 10, 25, 1, 10, tzinfo=UTC)
    context, reader = load_settings(root / "examples" / "windcube_vad.toml", end.date())
    start = end - timedelta(minutes=context.retrieval.averaging_minutes)
    context = replace(context, window=ProcessingWindow(start, end), processed_at=end)
    input_dir = root / "tests" / "data" / "windcube" / "input"
    files = sorted(p for p in input_dir.glob("*.nc") if "_01-0" in p.name or "_01-10-" in p.name)
    assert len(files) > 1

    level1, level2 = process_vad_files(
        [path.read_bytes() for path in files],
        context=context,
        reader_settings=reader,
        data_from=start,
        data_to=end,
    )

    assert level1.sizes["time"] > 0
    assert level2.sizes["time"] == 1
    np.testing.assert_array_equal(level2.time.values, [end.timestamp()])
    np.testing.assert_array_equal(level2.time_bnds.values, [[start.timestamp(), end.timestamp()]])
    assert (level2.qwind.values == 1).any()

    # Equivalent bounds in UTC+2 must select and retrieve the same observations.
    local = timezone(timedelta(hours=2))
    local_level1, local_level2 = process_vad_files(
        [path.read_bytes() for path in files],
        context=context,
        reader_settings=reader,
        data_from=start.astimezone(local),
        data_to=end.astimezone(local),
    )
    xr.testing.assert_identical(local_level1, level1)
    xr.testing.assert_identical(local_level2, level2)
    assert context.window.start == start
    assert context.window.end == end


def test_process_recent_halo_window() -> None:
    root = Path(__file__).parents[2]
    end = datetime(2021, 3, 1, 0, 30, tzinfo=UTC)
    context, reader = load_settings(root / "examples" / "halo_vad.toml", end.date())
    start = end - timedelta(minutes=context.retrieval.averaging_minutes)
    context = replace(context, window=ProcessingWindow(start, end), processed_at=end)
    input_dir = root / "tests" / "data" / "streamline" / "input"
    file = sorted(input_dir.glob("*.hpl"))[0]

    level1, level2 = process_vad_files(
        [file.read_bytes()], context=context, reader_settings=reader, data_from=start, data_to=end
    )

    assert level1.sizes["time"] > 0
    assert level2.sizes["time"] == 1
    np.testing.assert_array_equal(level2.time.values, [end.timestamp()])
    np.testing.assert_array_equal(level2.time_bnds.values, [[start.timestamp(), end.timestamp()]])
    assert (level2.nvrad.values > 0).any()
