# Processing a recent VAD window

NRT means **Near Real Time**: processing measurements shortly after they arrive.

The removed legacy `hpl_l1_l2nrt` and `hpl_l2nrt` commands aimed to process the most recent `AVG_MIN` minutes. The typed Python API can process a recent window with `process_vad_files`, for Halo or WindCube VAD. This is a way to obtain a similar product; it has not been shown to reproduce the separate legacy NRT algorithm or all of its metadata and quality flags.

The caller must select the input files. Include every file containing measurements for the desired window, including files that started before the window and files from the previous day when crossing midnight. The legacy client searched around the window and also checked adjacent days; the example below does not discover files, wait for arrivals, or schedule repeated runs. Choose an end time appropriate for data availability; the example uses the most recent whole UTC minute.

For example, save the following as `recent_vad.py`, adapt **all instrument and retrieval settings** to the site, and run `uv run python recent_vad.py file1.nc file2.nc ...` from the repository. These example settings describe a WindCube; for Halo, set `system="halo"`, provide `.hpl` files and configure `range_gate_length` and other reader settings for that instrument.

```python
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from lidar_wind_toolbox import (
    InstrumentMetadata,
    ProcessingContext,
    ProcessingWindow,
    ProductMetadata,
    WindCubeLevel1ReaderSettings,
    WindRetrievalSettings,
    process_vad_files,
    write_dataset,
)

files = sorted({Path(name) for name in sys.argv[1:]})
if not files:
    raise SystemExit("Provide input files covering the processing window")

end = datetime.now(UTC).replace(second=0, microsecond=0)
retrieval = WindRetrievalSettings(
    number_of_directions=12,
    averaging_minutes=10,
    consensus_range_mps=3.0,
    consensus_percentage=60.0,
    snr_threshold_db=0.0,
    minimum_radial_velocities=10,
    condition_number_threshold=10.0,
    r2_threshold=0.95,
)
start = end - timedelta(minutes=retrieval.averaging_minutes)
context = ProcessingContext(
    window=ProcessingWindow(start=start, end=end),
    retrieval=retrieval,
    instrument=InstrumentMetadata(
        system="windcube",
        instrument_type="WindCube Scan",
        instrument_serial_number="197",
        latitude_deg=46.8,
        longitude_deg=6.9,
        altitude_m=490.0,
        wavelength_m=1.552e-6,
    ),
    product=ProductMetadata(
        title="Wind profile", institution="Example Institute", site_location="Example Site"
    ),
    scan_type="vad",
    processing_version="00",
    processed_at=datetime.now(UTC),
)
reader = WindCubeLevel1ReaderSettings(
    pulse_duration_s=4.01e-7,
    points_per_gate=10,
    pulses_per_direction=3000,
    pulse_repetition_frequency_hz=10000.0,
    fft_points=1024,
    focus_m=500.0,
)
level1, level2 = process_vad_files(
    [path.read_bytes() for path in files],
    context=context,
    reader_settings=reader,
    data_from=start,
    data_to=end,
)
write_dataset(level2, Path(f"recent-wind-{end:%Y%m%dT%H%MZ}.nc"))
```

The Level-2 retrieval uses the interval `[start, end)` and timestamps the resulting bin at `end`. The Level-1 preparation also retains up to one averaging interval before `start`; the retrieval itself uses the requested window. `process_vad_files` currently updates `context.window` to the supplied bounds, so use a fresh context if it is shared elsewhere. The writer replaces an existing file with the same name.

The caller is responsible for selecting complete inputs, defining latency and retry behavior, scheduling and monitoring runs, and checking quality flags. UTC-offset conventions, previous-day input selection and numerical agreement with legacy NRT require separate validation before claiming operational equivalence. The example does not create the legacy intermediate Level-1 file; `level1` is available in memory if it is needed.
