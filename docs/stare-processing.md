# Experimental vertical-stare processing

This guide describes the current implementation in `lidar_wind_toolbox/stare/processing.py`, `calculation.py`, and `quicklooks.py`. It uses the provided [`stare_awi_288.conf`](../examples/stare_awi_288.conf) and the AWI S/N 288 L1 observations for **20 July 2024**. Retrievals are **experimental** and require independent scientific validation.

See also [Stare code structure](stare-structure.md) and the shared [time contract](time-contract.md).

## Typed in-memory API

The experimental calculation accepts datasets and does not open or write files:

```python
from datetime import UTC, datetime

from lidar_wind_toolbox.stare import StareRetrievalSettings, retrieve_stare_epsilon

settings = StareRetrievalSettings(
    averaging_minutes=30,
    wind_support_elevation_deg=60.0,
    add_epsilon_uncertainty=True,
)
level2 = retrieve_stare_epsilon(
    stare_l1,  # xarray Dataset with dv and intensity
    wind_l2,   # xarray Dataset with wspeed
    settings=settings,
    start=datetime(2024, 7, 20, tzinfo=UTC),
    end=datetime(2024, 7, 21, tzinfo=UTC),
)
```

Explicit `start` and `end` must be timezone-aware; if omitted, they are inferred
from the UTC days of the stare timestamps. Bins are `[start, end)` and output
timestamps mark their ends; `time_bnds` contains the edges. In-memory output
times and bounds are Unix seconds. The former midpoint labels and `(start, end]`
bins have changed, and support wind is now interpolated at bin ends. The effects
on observed products require scientific review. `fit_lags=(1, 3)` includes both endpoints. The returned Level-2
dataset has no legacy `config` variable; file writing remains the caller's
responsibility. Lazy input datasets may load data from their source during
calculation. The config-based daily runner remains available as a Python function.

## 1. Inputs verified from the supplied AWI L1 file

Original uploaded copy: `awi_rao_dlidST00_l1_any_v04_20240720(1).nc`.

| Item | Value in the file |
| --- | --- |
| Instrument | Halo Photonics Stream Line XR+; serial number 288 |
| Site / institution | Lindenberg / AWI |
| Scan geometry | Stare; zenith = 0°, corresponding to 90° elevation |
| Time coverage | 2024-07-20 00:10:44 to 23:59:58 UTC (approximately) |
| Dimensions | `time=8873`, `range=250` |
| Range-gate centres | 24 to 11,976 m, separated by 48 m |
| Required stare variables | `dv(time,range)`, `intensity(time,range)`, `time`, `range` |
| Also present | `beta`, `delv`, `errdv`, `azi`, `zenith`, and others |
| Sampling | median difference ≈6.22 s; 71 gaps above 10 s, maximum ≈676 s |

The intensity metadata specifies `intensity = SNR + 1`; the implementation constructs a linear SNR-like input as `intensity - 1`. The configured `STARE_SNR_LIMIT=5.0` is used in a noise-normalized screening routine and **must not be interpreted as a threshold of 5 dB**.

## 2. Required files and directory layout

The daily driver appends `YYYY/YYYYMM/` to each configured path and `YYYYMMDD.nc` to each configured basename. Run from the repository root if using the relative directories in the example config:

```text
data/awi_288/
  stare/l1/2024/202407/
    awi_rao_dlidST00_l1_any_v04_20240720.nc
  wind/l2/2024/202407/
    awi_rao_dlidVAD00_l2_wind_v00_20240720.nc
  stare/l2/2024/202407/          # created by processing
  stare/ql/2024/202407/          # created by quicklooks
```

Rename the downloaded L1 copy to remove `(1)` before putting it into `stare/l1/2024/202407/`. The active AWI prefix in the example config matches that filename. The supporting wind filename above has now been **verified** using the supplied AWI VAD wind L2 file for 2024-07-20. It has 48 times, 250 height levels, and `wspeed` and `qwind` variables. Keep the observed input files in your own data directories rather than committing them with the code. **Wind time metadata matters:** `time` marks the end of the wind averaging interval (`time_bnds`), not its midpoint; the current processor uses that end timestamp directly for interpolation. This requires validation, particularly because many averaging intervals last ~10 minutes but occur every ~30 minutes.

**The wind L2 file is mandatory.** It must contain the selected horizontal wind-speed variable (default `wspeed`), with coordinates/dimensions suitable for interpolation to the stare sampling times and heights. The code accepts `height` directly or converts a `range` axis using `WIND_SUPPORT_ELEVATION_DEG` (60° in the supplied configuration).

## 3. Inspect input data before processing

Run in a Python environment with the toolbox dependencies installed (including the netCDF4 backend):

```python
from pathlib import Path
import numpy as np
import xarray as xr

l1 = Path("data/awi_288/stare/l1/2024/202407/awi_rao_dlidST00_l1_any_v04_20240720.nc")
with xr.open_dataset(l1) as ds:
    print(ds.sizes)
    assert {"dv", "intensity", "time", "range"} <= set(ds.variables)
    assert ds["dv"].dims == ("time", "range")
    dt_s = np.diff(ds.time.values) / np.timedelta64(1, "s")
    print("Median interval (s):", np.median(dt_s))
    print("Gaps > 10 s:", np.count_nonzero(dt_s > 10))
    print("Maximum gap (s):", dt_s.max())

wind = Path("data/awi_288/wind/l2/2024/202407/awi_rao_dlidVAD00_l2_wind_v00_20240720.nc")
assert wind.is_file(), "A matching observed wind L2 file is required for epsilon processing"
with xr.open_dataset(wind) as ds:
    assert "wspeed" in ds
    print(ds["wspeed"].dims, ds["wspeed"].sizes)
```

This check is deliberately independent of the epsilon computation. Both real input files were supplied for this test; the source-code ZIP excludes the raw observations, so users must supply their own data paths.

## 4. Run the retrieval

For files at explicit paths, the typed runner writes a Level-2 product using the
same settings and time contract as the in-memory API:

```python
from datetime import UTC, datetime
from pathlib import Path
from lidar_wind_toolbox.stare import StareRetrievalSettings, run_stare_files

run_stare_files(
    Path("stare-l1.nc"), Path("wind-l2.nc"), Path("stare-l2.nc"),
    settings=StareRetrievalSettings(averaging_minutes=30),
    start=datetime(2024, 7, 20, tzinfo=UTC),
    end=datetime(2024, 7, 21, tzinfo=UTC),
    overwrite=False,
)
```

The legacy daily runner still accepts the example config and writes the Level-2 NetCDF. It no longer requires the removed legacy client or command:

```python
from datetime import datetime
from lidar_wind_toolbox.config import config
from lidar_wind_toolbox.stare.processing import run_stare_l2_daily
from lidar_wind_toolbox.stare.quicklooks import write_stare_l2_quicklooks

settings = config.gen_confDict("examples/stare_awi_288.conf")
day = datetime(2024, 7, 20)
output_file = run_stare_l2_daily(day, settings)
quicklooks = write_stare_l2_quicklooks(output_file, day, settings)
print(output_file, quicklooks)
```

For quicklooks from an existing Level-2 file, call `write_stare_l2_quicklooks` with its path, date and the plotting settings. The typed in-memory API above is an alternative when input datasets are already available.

The typed quicklook API takes explicit output paths and optional display settings:

```python
from lidar_wind_toolbox.stare import StareQuicklookSettings, write_stare_quicklooks

write_stare_quicklooks(
    Path("stare-l2.nc"), datetime(2024, 7, 20, tzinfo=UTC),
    epsilon_path=Path("epsilon.png"),
    variance_path=Path("variance.png"),
    wmean_path=Path("wmean.png"),
    settings=StareQuicklookSettings(max_height_m=3000),
)
```

The processor screens line-of-sight velocity using the intensity-derived signal, computes lagged autocovariances and a Lenschow-style noise correction, and estimates `epsilon` using supporting horizontal wind speed. The supplied configuration uses 30-minute bins and lag indices 0–5, fitting indices 1–5 inclusively.

## 5. Outputs

The daily L2 file uses the configured basename, e.g. `awi_rao_dlidST00_l2_stare_v00_20240720.nc`, and contains time/height grids with:

| Variable | Description |
| --- | --- |
| `time_bnds` | Start and end of each UTC averaging interval |
| `epsilon` | Turbulent kinetic energy dissipation rate, m² s⁻³ |
| `qepsilon` | Retrieval flag: 1 = good by implemented finite/threshold checks, 0 = bad |
| `w_mean`, `w_std` | Screened mean vertical velocity; standard deviation of noise-corrected variance |
| `total_variance`, `atmospheric_variance`, `noise_variance` | Lag-covariance-derived variance terms, m² s⁻² |
| `n_samples`, `screen_fraction`, `snr_median` | Availability and screening diagnostics |
| `horizontal_wind_speed_for_epsilon`, `u_fill_flag` | Supporting wind speed and gap-fill provenance |
| Optional: `epsilon_uncertainty`, `atmospheric_variance_uncertainty`, `horizontal_wind_speed_for_epsilon_uncertainty` | Experimental uncertainty estimates when enabled |

`u_fill_flag` indicates 0 = original, unmodified wind speed (when smoothing windows are both one), 1 = smoothed observed value, 2 = value filled by time-domain smoothing or interpolation, 3 = value filled by height-domain smoothing or interpolation, 4 = nearest-neighbor fallback, and 5 = missing. The 2026-10-30 observed-wind validation identified and corrected a provenance-labeling bug: some wind values filled by rolling smoothing were previously assigned 5 (missing), leading to absent epsilon uncertainty estimates. `qepsilon=1` indicates passing the present numerical tests; **it is not proof of physical validity**. Numerical missing values may be stored using a `_FillValue` of `-999`.

## 6. Parameters and validation priorities

| Configuration | Supplied value | Interpretation / check |
| --- | --- | --- |
| `STARE_AVG_MIN` | `30` | Time-bin width in minutes |
| `STARE_SAMPLE_SPACING_SECONDS` | `6.0` | Assumed spacing in epsilon length-scale calculation; observed median ≈6.22 s and numerous gaps. The code estimates a nominal sample count from bin length / spacing, rather than each bin's valid count. |
| `STARE_ELEVATION_DEG` | `90.0` | Correct for the uploaded vertical-stare data |
| `WIND_SUPPORT_ELEVATION_DEG` | `60.0` | Only relevant when supporting wind data use range instead of height; confirm their scan geometry |
| `STARE_BEAM_DIVERGENCE_RAD` | `0.033` | Input to geometric length-scale correction. **Verify physical magnitude and full-angle vs half-angle convention**; the code parameter name says “half angle” yet the formula uses `sin(angle/2)`. |
| `STARE_SNR_LIMIT`, `STARE_N_NEGATIVES` | `5.0`, `37` | Cloudnet-like screening choices; assess retention of valid returns and contamination by noise |
| `STARE_LAGS`, `STARE_FIT_LAGS` | `0,1,2,3,4,5`; `1,5` | Lag covariance and the included fit-lag subset |
| `STARE_U_MIN`, `STARE_U_TIME_SMOOTH`, `STARE_U_HEIGHT_SMOOTH` | `0.1`, `6`, `3` | Input wind threshold and smoothing; inspect interpolation flags |
| `STARE_ADD_EPSILON_UNCERTAINTY` | `1` | Enable propagated estimate, using heuristic support-wind uncertainty assumptions (10%, 20%, 35% by provenance class) |

The code currently does not use `STARE_PRODUCT`/`STARE_TYPE` to dispatch retrievals; they are descriptive config entries. For scientific deployment, compare noise-corrected variance and `epsilon` against reference methods, test sensitivity to time gaps, and check the assumed divergence and uncertainty model.

## Verification status

- **Verified against the uploaded NetCDF metadata:** variable names, shapes, instrument/stare geometry, timestamps, sampling gaps and path-prefix mismatch.
- **Historical full-day observational computational test:** AWI stare L1 (8,873 profiles) and the matching *observed* VAD wind L2 (48 times, 250 heights) were processed for 2024-07-20 before the time-contract change. A 48 × 250 retrieval grid, NetCDF output and three PNG quicklooks were produced. The updated retrieval has yet to be checked on those data. See [the observed-data validation report](observed-validation-20240720.md).
- **Regression tests:** synthetic cases cover the time contract, retrieval, configuration and path handling, quicklooks and wind fill flags. Run `uv run pytest -q`.
- **NetCDF backend caveat:** this environment lacks `netCDF4`, so the observed input NetCDF4 files were read with `h5py` into xarray and the resulting Level-2 dataset was written/reopened as an uncompressed SciPy NetCDF3. The standard compressed NetCDF4 CLI write path therefore remains untested here.

**Still unvalidated:** physical accuracy of epsilon, including the effect of the changed time bins and wind interpolation, outliers, time-gap assumptions and beam-divergence convention. A warning about poorly conditioned autocovariance fits appeared in the historical observational run; inspect the detailed report before using the generated fields scientifically.
