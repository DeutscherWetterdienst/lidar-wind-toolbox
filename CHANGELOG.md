# Development changelog

## Correct WindCube height bounds

- Construct WindCube range bounds around the line-of-sight range before projecting them to height. Previously already vertical heights were projected a second time, causing many height coordinates to fall outside their bounds. Wind vectors and height coordinates are unchanged; Level-2 `height_bnds` change. The assumption that the reported radial gate length defines these bounds remains subject to scientific review.

## Restore wind quality condition-number convention

- Compute the condition number from the full geometry normalized by column before selecting valid beams, matching the historical reference convention. A zero geometry column produces an infinite condition number and fails the quality threshold.
- This changes `cn`, `qwind`, and the component flags derived from it; calculated wind vectors are unchanged. Both supplied VAD integration fixtures now match reference `qwind` and finite reference `cn`. Scientific review remains open, as do component-flag and bad-value masking differences.

## Stare file processing and quicklooks

- Replace the config-based Stare daily runner with `run_stare_files`, which takes typed settings and explicit paths. Existing Python callers must migrate.
- Remove the remaining config-based in-memory Stare adapter and `.conf` parser; supply `StareRetrievalSettings` directly. Historical configuration examples are retained for reference.
- Replace config-based Stare quicklook functions and filename builders with `write_stare_quicklooks`, typed display settings and explicit output paths. Existing Python callers must migrate; filenames are now chosen by the caller.
- Remove the config-based `main_proc` dispatcher and NetCDF writer. Python callers must use typed wind or Stare APIs and `write_dataset`. RHI and WindCube Stare branches previously returned empty placeholders and are not supported by the typed wind API.
- Remove the config-based standard, WindCube and experimental retrieval adapters, including their legacy parameter and output mappings. Use `retrieve_vad` or `retrieve_array` with typed settings; fixed legacy UTC offsets must be converted to aware UTC bounds.
- Remove the legacy Level-1 merger, config-based reader wrappers and `hpl_files` workflow. The typed readers and explicit input files replace them; automatic legacy file discovery is no longer available. See `docs/recent-vad.md` for short-window processing.

## Align Stare and VAD time conventions — 2026-12-14

- Stare now bins observations as `[start, end)` and labels each bin with its end, matching VAD. Previously it used `(start, end]` and midpoint labels. Wind support is consequently interpolated at the new bin-end timestamps.
- Stare Level-2 products now include `time_bnds`; in-memory product times and bounds are floating-point Unix seconds, like VAD. Explicit bounds in the typed Stare API must be timezone-aware. Existing naive bounds supplied to the lower-level legacy path continue to mean UTC.
- This is a deliberate change to experimental results, not a numerical equivalence claim. For the synthetic regression fixture, the first three epsilon values changed from approximately `[6.72187e-5, 2.11131e-4, 1.16135e-5]` to `[6.66359e-5, 2.11897e-4, 1.02168e-5]` because the bin membership changed. The effect on observed products and the wind-support interpolation still requires scientific review.

## Observed wind L2 integration and provenance fix — 2026-10-30

- Process a full observed AWI stare day (2024-07-20, instrument 288) with its matching observed VAD wind L2: 48 × 250 output grid, 4,345 non-missing epsilon retrievals, three quicklooks.
- Fix `build_u_for_epsilon_xr` incorrectly labeling some finite rolling-smoothed support wind speeds as missing (flag 5). Time- and height-smoothed gap fills now receive flags 2 and 3, respectively; this restores uncertainty estimates for affected retrieved cells.
- Add two regression tests for smoothing provenance and the unsmoothed original-value flag (12 tests passing).
- Add observed-data validation report; document suspicious epsilon outliers and a polyfit rank warning. Physics and numeric `qepsilon` criteria remain unchanged.
- Verified observed processing and uncompressed NetCDF3 write/read using an HDF5 input adapter; normal compressed NetCDF4 CLI output is still untested in this environment.

## Experimental stare documentation and CLI update — 2026-10-30

- Implement `hpl2netCDFClient.stareql()` for quicklook generation from an **existing** stare L2 NetCDF.
- Route `l1_stare_l2wql` to `dailystarewql()` and retain `starewql` for plots only.
- Apply `NC_STARE_L2_QL_BASENAME` in quicklook filenames (fallback: `NC_STARE_L2_BASENAME`).
- Share daily L2 filename construction between processing and plotting; avoid creating input directories just by constructing filenames.
- Require explicit `-u/--url` on CLI rather than relying on a developer-specific Windows path.
- Improve CLI command descriptions and remove duplicate stare processing import.
- Correct two Python string-literal escape warnings in legacy HPL header parsing (regular-expression semantics unchanged).
- Add AWI instrument 288 example and stare processing instructions; expand README.
- Remove redundant standard-library runtime dependencies from setup metadata, include the Markdown README in package metadata, and use package discovery.
- Add synthetic quicklook and command-dispatch regression tests.

**Not changed:** epsilon retrieval physics, the O'Connor length-scale formula, assumed sampling interval, beam-divergence convention, default screening, uncertainty model, the wind processing algorithms.

**Outstanding:** verify geometrical beam divergence and sampling assumptions, validate epsilon scientifically against independent observations, verify production compressed NetCDF4 CLI output, extend regression coverage to wind and NRT modes.
