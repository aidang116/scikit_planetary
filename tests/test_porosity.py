import numpy as np
import pytest
from scikit_planetary.porosity import calculate_grain_density, calculate_macroporosity


class TestCalculateGrainDensity:
    """Unit tests for modal mineral grain density calculation."""

    def test_pure_single_endmember(self):
        """A 100% pure endmember must return its exact mineral density."""
        f = np.array([1.0, 0.0, 0.0])
        densities = np.array([3.32, 3.55, 7.87])  # Olivine, pyroxene, Fe-Ni metal
        assert calculate_grain_density(f, densities) == pytest.approx(3.32)

    def test_analytical_two_component_mixture(self):
        """Verify against exact hand-calculated mass-fraction harmonic mean."""
        # 50% olivine (3.30 g/cm3) + 50% Fe-Ni metal (7.90 g/cm3)
        # Volume average = 0.5 * 3.30 + 0.5 * 7.90 = 5.60 g/cm3
        f = [0.5, 0.5]
        densities = [3.30, 7.90]
        assert calculate_grain_density(f, densities) == pytest.approx(5.60, rel=1e-12)

    def test_unnormalized_fractions_handled_consistently(self):
        """Scaling all volume fractions by a constant should yield the same grain density."""
        densities = np.array([3.20, 3.50, 2.20])
        f_norm = np.array([0.50, 0.30, 0.20])
        f_scaled = f_norm * 0.95

        assert calculate_grain_density(f_scaled, densities) == pytest.approx(
            calculate_grain_density(f_norm, densities), rel=1e-12
        )

    def test_bounded_between_min_and_max_endmember_densities(self):
        """Effective grain density must always lie within [min(rho), max(rho)]."""
        rng = np.random.default_rng(42)
        densities = np.array([2.15, 3.28, 3.52, 5.20, 7.85])
        for _ in range(20):
            f = rng.dirichlet(np.ones(len(densities)))
            rho_g = calculate_grain_density(f, densities)
            assert np.min(densities) <= rho_g <= np.max(densities)

    def test_nan_or_all_zero_fractions_return_nan(self):
        """NaN inputs or all-zero abundance vectors should safely return NaN."""
        assert np.isnan(calculate_grain_density([0.0, 0.0], [3.3, 3.5]))
        assert np.isnan(calculate_grain_density([0.5, np.nan], [3.3, 3.5]))
        assert np.isnan(calculate_grain_density([0.5, 0.5], [3.3, np.nan]))

    @pytest.mark.parametrize(
        "f, rho",
        [
            ([0.5, 0.5], [3.3]),             # Mismatched shapes
            ([], []),                         # Empty arrays
            ([[0.5, 0.5]], [[3.3, 3.5]]),     # 2D arrays
            ([-0.1, 1.1], [3.3, 3.5]),        # Negative volume fraction
            ([0.5, 0.5], [3.3, 0.0]),         # Zero density
            ([0.5, 0.5], [3.3, -1.0]),        # Negative density
        ],
    )
    def test_invalid_inputs_raise_value_error(self, f, rho):
        """Invalid dimensions, negative abundances, or non-positive densities raise ValueError."""
        with pytest.raises(ValueError):
            calculate_grain_density(f, rho)

class TestCalculateMacroporosity:
    """Unit tests for bulk macroporosity calculation."""

    def test_valid_scalar_values(self):
        """Standard rubble-pile porosity should evaluate 1 - rho_bulk / rho_grain."""
        # Itokawa-like: bulk = 1.9 g/cm3, grain = 3.4 g/cm3 -> P = 1 - 1.9/3.4 ≈ 0.441176
        assert calculate_macroporosity(1.9, 3.4) == pytest.approx(1.0 - 1.9 / 3.4)
        # Zero porosity when bulk equals grain density
        assert calculate_macroporosity(3.4, 3.4) == pytest.approx(0.0)

    def test_unconstrained_and_invalid_inputs_return_nan(self):
        """Bulk density > grain density or non-positive/NaN inputs must return NaN."""
        assert np.isnan(calculate_macroporosity(3.6, 3.4))
        assert np.isnan(calculate_macroporosity(0.0, 3.4))
        assert np.isnan(calculate_macroporosity(-1.2, 3.4))
        assert np.isnan(calculate_macroporosity(2.0, 0.0))
        assert np.isnan(calculate_macroporosity(np.nan, 3.4))
        assert np.isnan(calculate_macroporosity(2.0, np.nan))

    def test_vectorized_array_support(self):
        """Should support element-wise calculation across NumPy arrays."""
        rb = np.array([1.7, 3.5, 2.0])
        rg = np.array([3.4, 3.4, 4.0])
        res = calculate_macroporosity(rb, rg)

        assert res.shape == (3,)
        assert res[0] == pytest.approx(0.5)
        assert np.isnan(res[1])
        assert res[2] == pytest.approx(0.5)
