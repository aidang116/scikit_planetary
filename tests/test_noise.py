import numpy as np
import pytest
from scikit_planetary.noise import (
    calculate_channel_noise,
    estimate_ar1_autocorrelation,
    generate_ar1_noise,
)




class TestCalculateChannelNoise:
    """Unit tests for spectral channel noise estimation."""

    def test_output_shape_and_dtype(self):
        """Output shape should match (n_channels, n_spectra) and return float."""
        rng = np.random.default_rng(42)
        ssa = rng.uniform(0.1, 0.8, size=(50, 12))
        noise = calculate_channel_noise(ssa, window_size=5)

        assert noise.shape == ssa.shape
        assert np.issubdtype(noise.dtype, np.floating)

    def test_noise_floor_enforced_on_flat_spectra(self):
        """Constant/flat spectra have zero std and must hit the 0.002 floor."""
        ssa_flat = np.full((30, 4), 0.5)
        noise = calculate_channel_noise(ssa_flat, window_size=5)

        np.testing.assert_allclose(noise, 0.002)

    def test_analytical_step_window(self):
        """Verify exact rolling std values against manual calculation."""
        # Single spectrum with 5 channels: [0.0, 0.0, 1.0, 0.0, 0.0], window_size=3 (pad=1)
        # Padded: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        # Windows:
        # j=0: [0, 0, 0] -> std = 0.0 -> floored to 0.002
        # j=1: [0, 0, 1] -> std = sqrt(2/9) ≈ 0.47140452
        # j=2: [0, 1, 0] -> std = sqrt(2/9)
        # j=3: [1, 0, 0] -> std = sqrt(2/9)
        # j=4: [0, 0, 0] -> std = 0.0 -> floored to 0.002
        ssa = np.array([[0.0], [0.0], [1.0], [0.0], [0.0]])
        noise = calculate_channel_noise(ssa, window_size=3)

        expected_peak = np.sqrt(2.0 / 9.0)
        expected = np.array([[0.002], [expected_peak], [expected_peak], [expected_peak], [0.002]])

        np.testing.assert_allclose(noise, expected, rtol=1e-12)

    def test_noise_scales_with_signal_variance(self):
        """Higher-noise spectra should produce higher estimated channel noise."""
        rng = np.random.default_rng(123)
        base = np.linspace(0.2, 0.6, 100)[:, None]

        low_noise_spec = base + rng.normal(0, 0.01, size=(100, 10))
        high_noise_spec = base + rng.normal(0, 0.05, size=(100, 10))

        est_low = calculate_channel_noise(low_noise_spec, window_size=5)
        est_high = calculate_channel_noise(high_noise_spec, window_size=5)

        assert np.mean(est_high) > np.mean(est_low)
        # Rolling std of Gaussian noise with sigma=0.05 should be roughly around 0.05
        assert np.mean(est_high) == pytest.approx(0.05, rel=0.15)

    def test_spectra_independence(self):
        """Modifying one spectrum column must not affect other columns."""
        rng = np.random.default_rng(7)
        ssa = rng.uniform(0.1, 0.7, size=(40, 3))
        noise_orig = calculate_channel_noise(ssa, window_size=5)

        ssa_modified = ssa.copy()
        ssa_modified[:, 1] *= 10.0
        noise_mod = calculate_channel_noise(ssa_modified, window_size=5)

        np.testing.assert_array_equal(noise_orig[:, 0], noise_mod[:, 0])
        np.testing.assert_array_equal(noise_orig[:, 2], noise_mod[:, 2])
        assert not np.array_equal(noise_orig[:, 1], noise_mod[:, 1])

    def test_float32_and_float64_input_arrays(self):
        """Function should preserve floating-point dtypes cleanly without underflowing the floor."""
        for dtype in (np.float32, np.float64):
            ssa = np.array([[0.0], [1.0], [0.0], [1.0], [0.0]], dtype=dtype)
            noise = calculate_channel_noise(ssa, window_size=3)

            assert noise.dtype == dtype
            assert np.all(noise >= np.float32(0.002))

class TestAr1NoiseUtilities:
    """Unit tests for AR(1) residual autocorrelation estimation and noise synthesis."""

    def test_estimate_ar1_fallback_on_short_or_constant_residuals(self):
        """Short (<= 2) or zero-variance residual arrays must return default_phi."""
        assert estimate_ar1_autocorrelation([0.01, -0.01], default_phi=0.65) == pytest.approx(0.65)
        assert estimate_ar1_autocorrelation(np.zeros(20), default_phi=0.50) == pytest.approx(0.50)

    def test_estimate_ar1_clamps_to_bounds(self):
        """Monotonic trend residuals have r ~ 1.0 and must clamp to upper clip_bound."""
        monotonic_res = np.linspace(-0.1, 0.1, 50)
        phi = estimate_ar1_autocorrelation(monotonic_res, clip_bounds=(-0.8, 0.8))
        assert phi == pytest.approx(0.8)

    def test_generate_ar1_stationary_variance_and_lag_correlation(self):
        """Generated AR(1) series should match target marginal std and lag-1 correlation."""
        rng = np.random.default_rng(123)
        sigma = 0.02
        phi_true = 0.70
        series = generate_ar1_noise(n_channels=20_000, sigma=sigma, phi=phi_true, rng=rng)

        assert series.shape == (20_000,)
        assert np.std(series) == pytest.approx(sigma, rel=0.05)
        assert estimate_ar1_autocorrelation(series) == pytest.approx(phi_true, abs=0.03)

    def test_generate_ar1_reproducibility_with_rng(self):
        """Identical Generator seeds must produce bit-for-bit identical noise vectors."""
        n1 = generate_ar1_noise(50, sigma=0.01, phi=0.6, rng=np.random.default_rng(99))
        n2 = generate_ar1_noise(50, sigma=0.01, phi=0.6, rng=np.random.default_rng(99))
        np.testing.assert_array_equal(n1, n2)

    @pytest.mark.parametrize(
        "n_channels, sigma, phi",
        [
            (0, 0.01, 0.5),
            (-5, 0.01, 0.5),
            (10, -0.01, 0.5),
            (10, 0.01, 1.0),
            (10, 0.01, -1.0),
        ],
    )
    def test_generate_ar1_invalid_parameters_raise_value_error(self, n_channels, sigma, phi):
        """Non-positive n_channels, negative sigma, or |phi| >= 1 must raise ValueError."""
        with pytest.raises(ValueError):
            generate_ar1_noise(n_channels=n_channels, sigma=sigma, phi=phi)
