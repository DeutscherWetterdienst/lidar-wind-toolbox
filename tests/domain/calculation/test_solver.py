"""Small linear systems with analytically calculable solutions."""

import numpy as np
import pytest

from lidar_wind_toolbox.domain.calculation.solver import calculate_r2, solve_retrieval


def test_least_squares_solution_and_propagated_uncertainty() -> None:
    # The two observations of u average to 3; independent errors of 1 give
    # sigma_u = sqrt((1/2)^2 + (1/2)^2). The other components occur once.
    geometry = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]])
    radial_velocity = np.array([2.0, 3.0, 4.0, 4.0])
    uncertainty = np.array([1.0, 2.0, 3.0, 1.0])

    estimate, propagated = solve_retrieval(geometry, radial_velocity, uncertainty)

    np.testing.assert_allclose(estimate, [3.0, 3.0, 4.0], atol=1e-12)
    np.testing.assert_allclose(propagated, [np.sqrt(0.5), 2.0, 3.0], atol=1e-12)


def test_r2_compares_residual_variance_to_observed_variance() -> None:
    # Residual sum of squares is 2; total sum of squares is 8.
    r2 = calculate_r2(np.array([1.0, 5.0, 6.0]), np.eye(3), np.array([2.0, 4.0, 6.0]))
    assert r2 == pytest.approx(0.75)


def test_r2_is_undefined_for_constant_observations() -> None:
    assert np.isnan(calculate_r2(np.array([2.0, 2.0, 2.0]), np.eye(3), np.full(3, 2.0)))
