# Time contract for VAD and Stare processing

The typed Halo and WindCube VAD paths and the typed Stare API represent instants in UTC. Explicit Python `datetime` processing bounds must be timezone-aware and are converted to UTC; the end must be after the start. Nonexistent local times during a daylight-saving transition are rejected. For ambiguous local times, Python's `fold` selects the first or second occurrence; alternatively, supply UTC instants.

Both retrievals require a window duration that is an exact positive multiple of `averaging_minutes`. Level-2 bins are half-open `[start, end)`; a sample at the final end is excluded, and each output timestamp is the bin end, with edges in `time_bnds`.

`process_vad_files` uses its `data_from` and `data_to` bounds without modifying the caller's context. VAD Level-1 preparation retains up to one additional averaging interval before `start` and selects through `end` inclusively; that lookback does not extend the Level-2 interval. `wind-lidar-vad --date` selects one UTC calendar day.

For `retrieve_stare_epsilon`, either bound may be omitted: the start defaults to midnight at the beginning of the earliest sample's UTC day, and the end to midnight after the latest sample's UTC day. Thus a final sample exactly at midnight is included in the following day. The lower-level `lvl2_stare_epsilon` and config-based daily runner retain compatibility with naive UTC bounds. Supplying naive explicit bounds to the typed API is a breaking change and now raises an error.

For scan and Stare input samples, numeric arrays represent Unix **seconds** since 1970-01-01 00:00:00 UTC, including fractional seconds. Timezone-free NumPy `datetime64` values are interpreted as UTC; timezone-aware datetime objects are converted to UTC. Missing timestamps (`NaT`, or non-finite numeric values) are not assigned to a bin. Stare also excludes missing supporting-wind timestamps and requires at least one valid timestamp in each input. Subsecond values are converted to nanosecond-resolution datetimes for binning, subject to the precision of the input representation.

The VAD array calculation and the Stare Level-2 in-memory product return bin timestamps and bounds as floating-point Unix seconds, whose precision is also limited by `float64`. The xarray/NetCDF output uses seconds since the UTC epoch; decoded `datetime64` coordinates do not themselves carry a timezone. NetCDF roundtrips and equivalent UTC/non-UTC processing bounds are covered by tests.

## Legacy domain inputs

`build_time_grid` also accepts **naive** bounds for existing direct callers. With `offset=0`, they mean UTC. A nonzero fixed `offset` is interpreted as local hours east of UTC and subtracted once to form UTC bounds. Do not combine this offset with timezone-aware bounds: the function rejects that combination. This fixed-offset compatibility convention does not model daylight-saving changes; use aware datetimes for those.

The separate `build_processing_intervals` helper may return a shorter final interval. A VAD retrieval window currently requires an exact multiple of the averaging interval, so a shorter interval cannot be passed through unchanged.

The legacy config-based VAD adapters retain their compatibility behavior except that ambiguous aware-bound-plus-offset input is rejected. Stare's change from `(start, end]` bins and midpoint labels to this contract also changes wind interpolation and potentially the results; scientific validation of the updated retrieval remains open.
