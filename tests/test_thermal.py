import numpy as np
import pytest
from scikit_planetary.thermal import calculate_thermal_emission_weights


class TestThermalEmissionWeights:
    """Unit tests for NEATM thermal tail spectral down-weighting."""

    def test_cold_outer_belt_body_returns_all_ones(self):
        """Bodies with subsolar temp <= 280 K (e.g., Main Belt at 2.8 AU) receive weight 1.0."""
        wv = np.linspace(0.4, 2.5, 50)
        weights = calculate_thermal_emission_weights(helio_dist=2.8, albedo=0.10, wv_vals=wv)

        assert weights.shape == wv.shape
        np.testing.assert_array_equal(weights, np.ones_like(wv))

    def test_short_wavelengths_unattenuated_even_when_hot(self):
        """Wavelengths <= 1.8 µm must stay at 1.0 even for hot Near-Earth Asteroids."""
        wv = np.array([0.4, 1.0, 1.5, 1.8])
        weights = calculate_thermal_emission_weights(helio_dist=1.0, albedo=0.05, wv_vals=wv)

        np.testing.assert_array_equal(weights, np.ones_like(wv))

    def test_analytical_warm_nea_values(self):
        """Verify exact weights against the analytical NEATM formula at 1.0 AU."""
        helio_dist = 1.0
        albedo = 0.05
        wv = np.array([1.5, 1.8, 2.2, 2.5])

        # Analytical calculation
        S_0 = 1361.0
        sigma = 5.670374e-8
        eta = 1.20
        eps = 0.90
        T_ss = ((1.0 - albedo) * S_0 / (eta * eps * sigma * (helio_dist**2))) ** 0.25
        assert T_ss > 280.0

        thermal_factor = (T_ss / 300.0) ** 4 * np.maximum(0.0, wv - 1.8) ** 2
        expected = 1.0 / (1.0 + 0.8 * thermal_factor)

        weights = calculate_thermal_emission_weights(helio_dist, albedo, wv)
        np.testing.assert_allclose(weights, expected, rtol=1e-12)

    def test_monotonic_suppression_beyond_18_um(self):
        """For hot objects, weights must strictly decrease as wavelength increases > 1.8 µm."""
        wv = np.linspace(1.8, 2.6, 20)
        weights = calculate_thermal_emission_weights(helio_dist=0.9, albedo=0.05, wv_vals=wv)

        assert np.all(weights > 0.0)
        assert np.all(weights <= 1.0)
        assert np.all(np.diff(weights) < 0)

    def test_physical_scaling_with_distance_and_albedo(self):
        """Closer distance or lower albedo raises T_ss and produces stronger down-weighting."""
        wv = np.array([2.4])

        w_near = calculate_thermal_emission_weights(helio_dist=0.8, albedo=0.10, wv_vals=wv)
        w_far = calculate_thermal_emission_weights(helio_dist=1.3, albedo=0.10, wv_vals=wv)
        assert w_near[0] < w_far[0]

        w_dark = calculate_thermal_emission_weights(helio_dist=1.0, albedo=0.04, wv_vals=wv)
        w_bright = calculate_thermal_emission_weights(helio_dist=1.0, albedo=0.45, wv_vals=wv)
        assert w_dark[0] < w_bright[0]

    @pytest.mark.parametrize("bad_dist", [0.0, -1.5, np.nan, np.inf, -np.inf])
    def test_invalid_helio_dist_falls_back_to_1_au(self, bad_dist):
        """Non-positive or non-finite heliocentric distances must default to 1.0 AU."""
        wv = np.array([1.0, 2.0, 2.5])
        expected = calculate_thermal_emission_weights(helio_dist=1.0, albedo=0.15, wv_vals=wv)
        actual = calculate_thermal_emission_weights(helio_dist=bad_dist, albedo=0.15, wv_vals=wv)

        np.testing.assert_allclose(actual, expected)

    @pytest.mark.parametrize("bad_albedo", [0.0, -0.2, np.nan, np.inf, -np.inf])
    def test_invalid_albedo_falls_back_to_010(self, bad_albedo):
        """Non-positive or non-finite albedos must default to 0.10."""
        wv = np.array([1.0, 2.0, 2.5])
        expected = calculate_thermal_emission_weights(helio_dist=1.1, albedo=0.10, wv_vals=wv)
        actual = calculate_thermal_emission_weights(helio_dist=1.1, albedo=bad_albedo, wv_vals=wv)

        np.testing.assert_allclose(actual, expected)

    def test_accepts_1d_and_2d_numpy_grids(self):
        """Should preserve shape across 1D and 2D wavelength arrays."""
        wv_1d = np.array([1.0, 2.0, 2.5])
        w_1d = calculate_thermal_emission_weights(1.0, 0.05, wv_1d)
        assert isinstance(w_1d, np.ndarray)
        assert w_1d.shape == (3,)
        assert np.issubdtype(w_1d.dtype, np.floating)

        wv_2d = np.array([[1.0, 2.0], [2.2, 2.5]])
        w_2d = calculate_thermal_emission_weights(1.0, 0.05, wv_2d)
        assert w_2d.shape == (2, 2)

