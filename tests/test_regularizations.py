import numpy as np
import pytest
from scikit_planetary.regularizations import calculate_l1_sparsity_penalty


class TestL1SparsityPenalty:
    """Unit tests for albedo-dependent L1 sparsity regularization weights."""

    def test_reference_albedo_value(self):
        """At the reference albedo of 0.03, exp(0) == 1 so penalty must equal 1.5e-4."""
        assert calculate_l1_sparsity_penalty(0.03) == pytest.approx(1.5e-4, rel=1e-12)

    def test_analytical_endpoints(self):
        """Verify exact outputs at the clamped endpoints (0.02 and 0.50)."""
        low_expected = 5e-5 + 1e-4 * np.exp(-12.0 * (0.02 - 0.03))   # ~1.627497e-4
        high_expected = 5e-5 + 1e-4 * np.exp(-12.0 * (0.50 - 0.03))  # ~5.03553e-5

        assert calculate_l1_sparsity_penalty(0.02) == pytest.approx(low_expected, rel=1e-12)
        assert calculate_l1_sparsity_penalty(0.50) == pytest.approx(high_expected, rel=1e-12)

    def test_strict_bounds(self):
        """All outputs must remain positive and bounded between asymptotic floor and max clamp."""
        max_bound = 5e-5 + 1e-4 * np.exp(0.12)
        albedos = np.linspace(-0.5, 2.0, 500)
        penalties = calculate_l1_sparsity_penalty(albedos)

        assert np.all(np.isfinite(penalties))
        assert np.all(penalties > 5e-5)
        assert np.all(penalties <= max_bound + 1e-18)

    def test_clamping_behavior(self):
        """Albedos below 0.02 or above 0.50 must clamp cleanly to boundary values."""
        low_bound = calculate_l1_sparsity_penalty(0.02)
        high_bound = calculate_l1_sparsity_penalty(0.50)

        assert calculate_l1_sparsity_penalty(-0.1) == pytest.approx(low_bound)
        assert calculate_l1_sparsity_penalty(0.0) == pytest.approx(low_bound)
        assert calculate_l1_sparsity_penalty(0.50) == pytest.approx(high_bound)
        assert calculate_l1_sparsity_penalty(0.85) == pytest.approx(high_bound)
        assert calculate_l1_sparsity_penalty(1.0) == pytest.approx(high_bound)

    def test_monotonic_decrease_in_active_range(self):
        """Higher albedo (higher SNR) must strictly correspond to lower L1 penalty."""
        albedos = np.linspace(0.02, 0.50, 100)
        penalties = calculate_l1_sparsity_penalty(albedos)
        assert np.all(np.diff(penalties) < 0)

    @pytest.mark.parametrize(
        "input_val, expected_shape",
        [
            (0.12, ()),
            ([0.02, 0.03, 0.25], (3,)),
            (np.full((6, 10), 0.18), (6, 10)),
        ],
    )
    def test_input_shapes_and_types(self, input_val, expected_shape):
        """Should preserve shape across scalars, Python lists, and 2D albedo maps."""
        result = calculate_l1_sparsity_penalty(input_val)
        result_arr = np.asarray(result)

        assert result_arr.shape == expected_shape
        assert np.issubdtype(result_arr.dtype, np.floating)
