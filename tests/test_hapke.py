import numpy as np
import pytest
from scikit_planetary.hapke import reflectance_to_ssa, ssa_to_reflectance


class TestHapkeConversions:
    """Unit tests for Hapke reflectance <-> single-scattering albedo conversions."""

    def test_zero_boundaries(self):
        """Zero reflectance must map to zero SSA and vice versa."""
        assert reflectance_to_ssa(0.0) == pytest.approx(0.0)
        assert ssa_to_reflectance(0.0) == pytest.approx(0.0)

    def test_known_analytical_values(self):
        """Verify against exact hand-calculated values of the two-stream formula."""
        # When w = 0.75, gamma = sqrt(1 - 0.75) = 0.5
        # R = (1 - 0.5) / (1 + 2 * 0.5) = 0.5 / 2.0 = 0.25
        assert ssa_to_reflectance(0.75) == pytest.approx(0.25)
        assert reflectance_to_ssa(0.25) == pytest.approx(0.75)

        # When w = 0.96, gamma = sqrt(0.04) = 0.2
        # R = (1 - 0.2) / (1 + 0.4) = 0.8 / 1.4 = 4/7
        assert ssa_to_reflectance(0.96) == pytest.approx(4.0 / 7.0)
        assert reflectance_to_ssa(4.0 / 7.0) == pytest.approx(0.96)

    @pytest.mark.parametrize("shape", [(100,), (10, 20), (5, 4, 3)])
    def test_round_trip_invertibility(self, shape):
        """Converting R -> w -> R within the unclipped SSA regime recovers original values."""
        rng = np.random.default_rng(42)
        # Keep R <= 0.98 so w = reflectance_to_ssa(R) stays below the 0.9999 SSA clamp
        R_orig = rng.uniform(0.0, 0.97, size=shape)

        w_est = reflectance_to_ssa(R_orig)
        R_recovered = ssa_to_reflectance(w_est)

        assert R_recovered.shape == shape
        np.testing.assert_allclose(R_recovered, R_orig, rtol=1e-12, atol=1e-12)

    def test_monotonicity(self):
        """Higher reflectance must strictly correspond to higher SSA within unclipped bounds."""
        R = np.linspace(0.0, 0.97, 50)
        w = reflectance_to_ssa(R)
        assert np.all(np.diff(w) > 0)

        R_back = ssa_to_reflectance(w)
        assert np.all(np.diff(R_back) > 0)

    def test_out_of_bounds_clipping(self):
        """Inputs outside [0.0, 0.9999] should be clipped cleanly without NaNs or Infs."""
        R_extreme = np.array([-0.5, -1e-6, 1.0, 1.5, 10.0])
        w = reflectance_to_ssa(R_extreme)

        assert np.all(np.isfinite(w))
        assert w[0] == pytest.approx(0.0)
        assert w[1] == pytest.approx(0.0)
        assert w[2] == pytest.approx(reflectance_to_ssa(0.9999))
        assert w[3] == pytest.approx(reflectance_to_ssa(0.9999))
        assert w[4] == pytest.approx(reflectance_to_ssa(0.9999))

        w_extreme = np.array([-0.2, 1.0, 2.0])
        R = ssa_to_reflectance(w_extreme)

        assert np.all(np.isfinite(R))
        assert R[0] == pytest.approx(0.0)
        assert R[1] == pytest.approx(ssa_to_reflectance(0.9999))
        assert R[2] == pytest.approx(ssa_to_reflectance(0.9999))

    def test_input_types(self):
        """Functions should accept Python scalars, Python lists, and NumPy arrays."""
        # Scalar
        w_scalar = reflectance_to_ssa(0.5)
        assert np.isscalar(w_scalar) or w_scalar.ndim == 0

        # Python list
        R_list = [0.1, 0.3, 0.6]
        w_from_list = reflectance_to_ssa(R_list)
        assert isinstance(w_from_list, np.ndarray)
        assert w_from_list.shape == (3,)
