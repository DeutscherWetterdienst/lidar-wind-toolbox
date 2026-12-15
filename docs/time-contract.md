# Time contract for VAD processing

The typed Halo and WindCube VAD paths represent instants in UTC. A Python `datetime` used as a processing bound must be timezone-aware. `ProcessingWindow` converts it to UTC and requires `end > start`. Nonexistent local times during a daylight-saving transition are rejected. For ambiguous local times, Python's `fold` selects the first or second occurrence; alternatively, supply UTC instants.

`process_vad_files` uses its `data_from` and `data_to` bounds without modifying the caller's context. The window duration must be an exact positive multiple of `averaging_minutes`. The Level-2 retrieval uses half-open bins `[start, end)`; a sample at the final end is excluded, and each output timestamp is the bin end. Level-1 preparation retains up to one additional averaging interval before `start` and selects through `end` inclusively; that lookback does not extend the Level-2 interval. `wind-lidar-vad --date` selects one UTC calendar day.

For scan samples, numeric arrays represent Unix **seconds** since 1970-01-01 00:00:00 UTC, including fractional seconds. Timezone-free NumPy `datetime64` values are interpreted as UTC; timezone-aware datetime objects are converted to UTC. Missing timestamps (`NaT`, or non-finite numeric values) are not assigned to a bin. Subsecond values are converted to nanosecond-resolution datetimes for binning, subject to the precision of the input representation.

The array calculation returns bin timestamps and bounds as floating-point Unix seconds, whose precision is also limited by `float64`. The xarray/NetCDF output uses seconds since the UTC epoch; decoded `datetime64` coordinates do not themselves carry a timezone. A NetCDF roundtrip and equivalent UTC/non-UTC processing bounds are covered by tests.

## Legacy domain inputs

`build_time_grid` also accepts **naive** bounds for existing direct callers. With `offset=0`, they mean UTC. A nonzero fixed `offset` is interpreted as local hours east of UTC and subtracted once to form UTC bounds. Do not combine this offset with timezone-aware bounds: the function rejects that combination. This fixed-offset compatibility convention does not model daylight-saving changes; use aware datetimes for those.

The separate `build_processing_intervals` helper may return a shorter final interval. A VAD retrieval window currently requires an exact multiple of the averaging interval, so a shorter interval cannot be passed through unchanged.

## Scope

This contract covers VAD input adapters, time-grid construction and Level-2 output. The experimental Stare API currently retains its own binning and time-convention requirements; it is not normalized by this VAD path. The legacy config-based adapters retain their compatibility behavior except that ambiguous aware-bound-plus-offset input is rejected.
