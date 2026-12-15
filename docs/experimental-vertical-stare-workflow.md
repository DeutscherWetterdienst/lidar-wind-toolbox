# Experimental vertical-stare workflow

**Inputs:** (1) a daily **stare L1** NetCDF file containing `dv`, `intensity`, `time`, and `range`; and (2) a daily **wind L2** NetCDF file with horizontal wind speed `wspeed` and compatible time/height coverage. L1 stare observations **alone are not sufficient** for the `epsilon` retrieval.

A supplied real-world example is the AWI Halo Stream Line XR+ stare dataset for **2024-07-20** (instrument S/N 288, 8,873 profiles × 250 range gates). The repository-ready configuration is in [`examples/stare_awi_288.conf`](../examples/stare_awi_288.conf), and detailed setup, input checks, outputs, and caveats are documented in **[`docs/stare-processing.md`](stare-processing.md)**.

After preparing both inputs, use the typed in-memory API or call the standalone config-based `run_stare_l2_daily` function. Optional quicklooks can be generated separately. See [stare processing](stare-processing.md#4-run-the-retrieval) for runnable examples; the former `wind-lidar-process` command and client have been removed.

The wind and stare paths are independent. The standard and experimental wind entry points share the same numerical retrieval core. Some legacy adapters still accept the following configuration keys:

Supported wind settings include:

| Config key | `WindRetrievalSettings` field |
| --- | --- |
| `AZIMUTH_OFFSET` (fallback: `BEARING`) | `azimuth_offset_deg` |
| `EX_AZI` (comma-separated corrected azimuths) | `excluded_azimuths_deg` |
| `N_HORI_DIRECTIONS` | `horizontal_directions` |
| `CNS_RANGE_VERTICAL` | `vertical_consensus_range_mps` |
| `CNS_PERCENTAGE_VERTICAL` | `vertical_consensus_percentage` |
| `SNR_THRESHOLD_VERTICAL` | `vertical_snr_threshold_db` |
