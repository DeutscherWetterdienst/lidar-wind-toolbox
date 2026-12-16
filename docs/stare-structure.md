# Experimental vertical-stare code

The stare path is kept separate so it does not constrain the typed wind VAD API. Its numerical output is experimental and is not scientifically validated. See [stare processing](stare-processing.md) for input requirements and validation caveats, and the shared [time contract](time-contract.md).

## Data flow

`run_stare_l2_daily` selects the daily stare Level-1 and supporting wind Level-2 files, then calls `write_stare_l2_file` → `process_stare_l2_file` → `process_stare_l2_from_ds` → `_retrieve_stare_internal` → `lvl2_stare_epsilon`. The last function accepts two xarray datasets and produces an internal `eps_ds` with epsilon, quality flags and diagnostics. Optionally, the caller adds uncertainty fields; `stare_output_to_xarray` builds the Level-2 dataset and the writer stores that product in NetCDF. `eps_ds` is not stored as a separate nested dataset: selected fields are converted, with float32 and missing-value handling, into the output variables.

## Boundaries

- `lidar_wind_toolbox/stare/calculation.py`: stare screening, wind-support interpolation, autocovariance and epsilon calculations, and optional uncertainty. Within this repository these are used by stare processing and tests.
- `lidar_wind_toolbox/stare/processing.py`: in-memory orchestration, configuration parsing, path construction, output conversion and daily file processing.
- `lidar_wind_toolbox/stare/quicklooks.py`: stare plot and output-file generation. These functions can be separated from calculation if plots are not needed.
- `main_proc.py` retains a legacy stare dispatch path alongside wind workflows. The legacy Level-1 merger also has stare-related selection. The former CLI and client have been removed; the standalone daily runner remains callable from Python.
- The old `stare_calc`, `stare_proc` and `stare_ql` module names are compatibility aliases. No consumers outside this repository have been checked.

The modern `retrieve_array` is a multi-beam wind-vector fit, not an epsilon algorithm. Stare needs its own calculation: it uses the temporal variability of vertical velocity together with horizontal wind from a wind Level-2 dataset. The typed settings, metadata, file I/O conventions and time-window approach can be reused, but the numerical algorithms should not be substituted for each other.

## Candidates for later review

- `quicklooks.py` contains commented-out plot implementations and private helpers (`_prepare_time_height`, `_plot_panel`, `_setup_time_axis`) with no active callers outside that obsolete code. Check downstream use before removing them.
- `calc_sigma_units` and `mdiff` in `calculation.py` have no active caller elsewhere in this repository; both are publicly named and may be imported externally. Keep them until their intended use is confirmed.
- Existing tests cover CLI dispatch, quicklooks, wind-fill flags and a synthetic epsilon/NetCDF regression. They do not establish scientific accuracy; reference observations and assumptions still need review.

The in-memory `retrieve_stare_epsilon` API accepts `StareRetrievalSettings` and
returns the Level-2 dataset without legacy config provenance. The legacy daily
runner parses its config at the boundary and calls the same calculation. Migrate
the daily runner only if that workflow is needed. Stare should not block
wind-domain or CLI work.
