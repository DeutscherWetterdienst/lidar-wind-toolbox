"""Geometry examples use angles above the horizon and distances in metres."""

import numpy as np

from lidar_wind_toolbox.domain.calculation.beam_geometry import (
    calculate_height_bounds,
    calculate_width,
    extract_or_calculate_heights,
)


def test_slanted_beam_geometry_at_30_degrees() -> None:
    ranges = np.array([100.0, 200.0])
    bounds = np.array([[75.0, 125.0], [175.0, 225.0]])
    original_bounds = bounds.copy()

    # sin(30°) = 1/2; a scan's horizontal diameter is 2 r cos(30°).
    np.testing.assert_allclose(extract_or_calculate_heights(30.0, ranges, None), [50, 100])
    np.testing.assert_allclose(calculate_width(30.0, ranges), np.sqrt(3) * ranges)
    np.testing.assert_allclose(calculate_height_bounds(30.0, bounds), original_bounds / 2)
    np.testing.assert_array_equal(bounds, original_bounds)


def test_provided_heights_take_precedence_over_calculated_heights() -> None:
    ranges = np.array([100.0, 200.0])
    measured_heights = np.array([60.0, 130.0])

    heights = extract_or_calculate_heights(30.0, ranges, measured_heights)

    np.testing.assert_array_equal(heights, [60.0, 130.0])
