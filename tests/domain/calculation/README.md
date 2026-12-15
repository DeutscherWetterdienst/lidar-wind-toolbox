# Domain calculation tests: review notes

Run `uv run pytest tests/domain/calculation`. These small synthetic examples make the expected behavior explicit; they are regression tests, not independent scientific validation. In particular, the known discrepancies in quality flags between current and older products remain open.

| Tests | Assumptions for scientific review |
| --- | --- |
| `test_beam_geometry.py` | Elevation is measured above the horizon. At 30°, height and range bounds are multiplied by sin(30°); horizontal scan width is 2 × range × cos(30°). Supplied heights take precedence. |
| `test_solver.py` and `test_solve_for_one_gate.py` | The fit is unweighted least squares. The uncertainty example assumes independent beam errors and propagates them through the pseudoinverse. A wind vector (3, 4, 2) m/s has horizontal speed 5 m/s and meteorological direction about 216.87°. At least three valid beams, or a higher configured minimum, are required. |
| `test_time_grid.py` | Intervals include their start and exclude their end; output timestamps mark the end. A positive offset of two hours shifts a naive local midnight to 22:00 UTC on the preceding day. This tests the present offset convention, not all timezone cases. |
| `test_beam_consensus.py` | Four horizontal directions and one vertical direction form five beams. Azimuth exclusions apply after bearing correction. In the example, two nearby velocities outvote one outlier, and insufficient signal leaves a missing beam. Both retrieval methods recover the known wind vector (4, 6, 0) m/s from ideal rays. |
| `test_quality.py` | A finite speed, minimum beam count, condition number at or below its threshold, and R² at or above its threshold are all required. Exact threshold values pass. |

Questions:

- Are the direction convention, beam geometry, error propagation and inclusive quality thresholds appropriate for the products?
- Are the consensus examples representative, including the treatment of the vertical beam, low SNR and excluded azimuths? The WindCube method currently derives its velocity half-range from the scan's observed minimum and maximum; please assess that choice separately.
- Which observed cases, expected values and numerical tolerances should supplement these ideal examples, especially for quality flags, missing data and boundary conditions?
- How should timezone-aware non-UTC inputs and `offset` interact? `build_time_grid` currently replaces the timezone with UTC rather than converting an aware datetime; this needs a separate contract and tests before relying on such inputs.
- Stare/epsilon has a separate calculation and is not covered by this domain test set; its experimental validation remains independent.
