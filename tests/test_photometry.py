import numpy as np
import pytest
from scikit_planetary.photometry import calculate_phase_reddening_coefficient


class TestPhaseReddeningCoefficient:
    """Unit tests for albedo-dependent phase-reddening slope estimation."""

    def test_logistic_midpoint(self):
        """At the inflection albedo of 0.09, output must equal 0.00012 + 0.00048 / 2."""
        expected_midpoint = 0.00012 + 0.00048 / 2.0  # 0.00036
        assert calculate_phase_reddening_coefficient(0.09) == pytest.approx(
            expected_midpoint, rel=1e-12
        )

    def test_analytical_values(self):
        """Verify exact outputs at the clamped endpoints (0.02 and 0.60)."""
        low_expected = 0.00012 + 0.00048 / (1.0 + np.exp(-18.0 * (0.02 - 0.09)))
        high_expected = 0.00012 + 0.00048 / (1.0 + np.exp(-18.0 * (0.60 - 0.09)))

        assert calculate_phase_reddening_coefficient(0.02) == pytest.approx(
            low_expected, rel=1e-12
        )
        assert calculate_phase_reddening_coefficient(0.60) == pytest.approx(
            high_expected, rel=1e-12
        )

    def test_strict_bounds(self):
        """All outputs must remain strictly within [0.00012, 0.00060]."""
        albedos = np.linspace(-0.5, 2.0, 500)
        coeffs = calculate_phase_reddening_coefficient(albedos)

        assert np.all(np.isfinite(coeffs))
        assert np.all(coeffs >= 0.00012)
        assert np.all(coeffs <= 0.00060)

    def test_clamping_behavior(self):
        """Albedos below 0.02 or above 0.60 must clamp to the boundary outputs."""
        low_bound = calculate_phase_reddening_coefficient(0.02)
        high_bound = calculate_phase_reddening_coefficient(0.60)

        assert calculate_phase_reddening_coefficient(0.0) == pytest.approx(low_bound)
        assert calculate_phase_reddening_coefficient(-0.1) == pytest.approx(low_bound)
        assert calculate_phase_reddening_coefficient(0.60) == pytest.approx(high_bound)
        assert calculate_phase_reddening_coefficient(0.85) == pytest.approx(high_bound)
        assert calculate_phase_reddening_coefficient(1.0) == pytest.approx(high_bound)

    def test_monotonicity_in_active_range(self):
        """Coefficient must strictly increase with albedo within [0.02, 0.60]."""
        albedos = np.linspace(0.02, 0.60, 100)
        coeffs = calculate_phase_reddening_coefficient(albedos)
        assert np.all(np.diff(coeffs) > 0)

    @pytest.mark.parametrize(
        "input_val, expected_shape",
        [
            (0.15, ()),
            ([0.05, 0.09, 0.30], (3,)),
            (np.full((8, 12), 0.25), (8, 12)),
        ],
    )
    def test_input_shapes_and_types(self, input_val, expected_shape):
        """Should preserve shape across scalars, Python lists, and 2D albedo maps."""
        result = calculate_phase_reddening_coefficient(input_val)
        result_arr = np.asarray(result)

        assert result_arr.shape == expected_shape
        assert np.issubdtype(result_arr.dtype, np.floating)

