# Range and height: current contract and review questions

Distances are in metres. `LidarScan.radial_range` and `range_bounds` describe distances along the line of sight from the instrument; `height_above_instrument` is a vertical distance from the instrument, not altitude above sea level. `prepare_result_from_scan` projects radial bounds to height with the sine of a representative elevation. If the scan provides `height_above_instrument`, that value is used for the Level-2 height coordinate; otherwise the height is derived from radial range and elevation. This is the current contract for conical wind retrieval, not a validated model for arbitrary scanning geometry.

## WindCube

The [WindCube Scan API](https://raw.githubusercontent.com/lidarapi/WindCubeScan/refs/heads/main/docs/api_data.json), endpoint `/configuration/scan_parameters/:id?` (version 2.1.0), defines `range` as the line-of-sight distance to each gate centre, `measurement_height` as vertical distance from the instrument, and `range_gate_length` as the radial gate dimension. It describes `scan_display_resolution` separately as the spacing of consecutive gate centres for regular distributions. The repository's WindCube input file also gives units of metres and documents these meanings in its NetCDF attributes.

The adapter currently assumes the reported radial gate length is the width for symmetric bounds about each `range` centre. Those radial bounds are projected once into height. This corrects the previous code, which constructed the bounds from `measurement_height` and projected those already-vertical values a second time. On the first supplied WindCube input sweep, `range[:4]` is approximately 155, 233, 311, 388 m; `measurement_height[:4]` is 150, 225, 300, 375 m; gate length is 75 m and elevation is 75°. The corrected first height bounds are approximately 113.50–185.94 m. The centre of the projected bounds differs from the supplied measurement height by at most 0.50 m over that sweep, consistent with rounding in the supplied coordinates. All 159 height coordinates fall inside their bounds; with the earlier double projection, 146 did not.

The existing Level-2 reference is not a reliable expected value for these bounds: for example, its first pair is `[112.5, 112.5]` m while its height is 150 m. Both entries were formed with subtraction in the historical `retrieval/windcube.py` at Git revision `1b31fad`. Thus the reference's wind values and flags remain useful, but its `height_bnds` cannot establish the desired scientific bounds. The correction changes height-bound metadata, not the computed wind values or height coordinates. Its physical-width assumption still needs review.

`windcube_scan` currently uses the first row of time-dependent `range` and `measurement_height`. Those values are constant across rays in the inspected test sweep, but the code does not verify that property for other files. The elevation for projection is the median of nonvertical rays, so variable elevation, moving instruments or non-conical scans require separate treatment.

## Halo

The [StreamLine v14 manual](https://www.inscc.utah.edu/~hoch/StreamLine-v14.pdf#page=26) and [v4 manual](https://www.inscc.utah.edu/~hoch/METCRAX2.0/HALO_INFO/StreamLine%20v4.pdf#page=26) show the HPL gate-centre formula `(gate index + 0.5) × gate length`. The [ARM Doppler Lidar handbook](https://www.arm.gov/publications/tech_reports/handbooks/dl_handbook.pdf#page=18) describes range as distance to the gate centre and elevation relative to horizontal. The product page describes [overlapping gates](https://halo-photonics.com/lidar-systems/streamline-allsky-series/): consecutive gates advance by one sample point, rather than one gate length.

For the existing 48 m / 16-point Halo HPL example, the reader produces centres 24, 72, 120 m in non-overlap mode. With the same gate indices interpreted using overlap settings, it produces 24, 27, 30 m. The latter is a synthetic interpretation of the supplied file, not a validation against an observed overlapping-gate file. The reader takes gate length and the overlap flag from explicit settings; these must describe the input file correctly.

Halo radial bounds are currently centred on these ranges with half-width `pulse_duration_s × speed_of_light / 4`. In the supplied Halo integration case, this produces height bounds about 55.60 m wide at 75°, whereas the reference uses about 46.36 m. Both have the same centres; the difference follows from the configured pulse duration of 3.84e-7 s versus the 48 m gate length. The source documents distinguish gate dimensions and pulse properties, but do not by themselves establish which extent should be represented as product bounds. Do not assume the reference or current width is scientifically correct without review.

## Blind zone and open review

`blindzone_gates` removes the first N height entries and their corresponding Level-2 variables. It does not remove individual directions or define a universal physical minimum distance. Its introduction in Git commit `35426e7` says that initial gates may be unusable for instrument-dependent technical reasons; it does not mention a mast. An azimuth exclusion instead excludes a direction at all ranges. A direction-and-range-specific obstruction mask is not provided by either option. The [StreamLine manual](https://www.inscc.utah.edu/~hoch/StreamLine-v14.pdf#page=23) notes that the minimum range depends on the instrument and that near-range contamination can affect a gate.

Questions:

- Should WindCube bounds represent the radial gate dimension projected to height, a different effective measurement volume, or vertical gate spacing? Should supplied `measurement_height` be the exact centre even when rounded radial coordinates yield a slight discrepancy?
- For Halo, should bounds use pulse length, gate length, another effective volume, or an instrument-specific rule? How should overlapping gates and configured versus HPL-header gate settings be validated?
- What is the intended policy for missing or varying elevation, time-varying range/height grids, and geometries other than conical VAD?
- Which instrument- and site-specific gates or azimuths should be excluded, and should an obstruction mask apply to particular directions and ranges?

The code tests the 30° projection, WindCube bounds with and without supplied heights, observed WindCube height containment, Halo gate-index spacing in both modes, and blind-zone trimming. These checks do not constitute independent scientific validation.
