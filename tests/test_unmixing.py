import numpy as np
import pytest
from scikit_planetary.unmixing import fcls_unmix_weathered_ssa, forward_weathered_ssa


@pytest.fixture
def synthetic_endmembers():
    """Create 3 distinct synthetic mineral SSA spectra over 0.4–2.5 µm."""
    wv = np.linspace(0.4, 2.5, 120)
    # Endmember 0: Olivine-like (broad 1.05 µm band)
    e0 = 0.45 - 0.18 * np.exp(-((wv - 1.05) / 0.18) ** 2)
    # Endmember 1: Pyroxene-like (1.0 µm and 2.0 µm bands)
    e1 = 0.55 - 0.15 * np.exp(-((wv - 0.95) / 0.12) ** 2) - 0.12 * np.exp(-((wv - 1.95) / 0.22) ** 2)
    # Endmember 2: Dark featureless carbon/opaque component
    e2 = np.full_like(wv, 0.08)

    E_ssa = np.column_stack([e0, e1, e2])
    return wv, E_ssa


class TestFclsUnmixWeatheredSsa:
    """Unit tests for FCLS unmixing with exponential space-weathering slope."""

    def test_pure_unweathered_endmember_recovery(self, synthetic_endmembers):
        """A pure unweathered endmember should recover [1, 0, 0] and S ≈ 0.0."""
        wv, E_ssa = synthetic_endmembers
        y_ssa = E_ssa[:, 0].copy()

        f, S_opt, fun = fcls_unmix_weathered_ssa(E_ssa, y_ssa, wv)

        np.testing.assert_allclose(f, [1.0, 0.0, 0.0], atol=1e-3)
        assert S_opt == pytest.approx(0.0, abs=1e-3)
        assert fun == pytest.approx(0.0, abs=1e-7)

    def test_synthetic_mixture_and_weathering_recovery(self, synthetic_endmembers):
        """Should accurately recover both mixing abundances and exponential slope S."""
        wv, E_ssa = synthetic_endmembers
        f_true = np.array([0.50, 0.35, 0.15])
        S_true = 0.28

        y_ssa = np.exp(-S_true * (wv - 0.55)) * (E_ssa @ f_true)
        f_est, S_est, fun = fcls_unmix_weathered_ssa(E_ssa, y_ssa, wv)

        np.testing.assert_allclose(f_est, f_true, atol=5e-3)
        assert S_est == pytest.approx(S_true, abs=5e-3)
        assert fun < 1e-6

    def test_fcls_physical_constraints_always_hold(self, synthetic_endmembers):
        """Abundances must be non-negative, sum to 1.0, and S must stay within [-0.15, 1.50]."""
        wv, E_ssa = synthetic_endmembers
        rng = np.random.default_rng(42)
        y_noisy = np.clip(E_ssa @ np.array([0.2, 0.7, 0.1]) + rng.normal(0, 0.01, len(wv)), 0.01, 0.99)

        f, S_opt, fun = fcls_unmix_weathered_ssa(E_ssa, y_noisy, wv)

        assert f.shape == (E_ssa.shape[1],)
        assert np.all(f >= 0.0)
        assert np.all(f <= 1.0)
        assert np.sum(f) == pytest.approx(1.0, abs=1e-12)
        assert -0.15 <= S_opt <= 1.50
        assert np.isfinite(fun)

    def test_small_abundance_thresholding_and_renormalization(self, synthetic_endmembers):
        """Trace abundances below 0.005 must be zeroed out and remaining fractions renormalized to 1."""
        wv, E_ssa = synthetic_endmembers
        # True mixture has 0.002 (< 0.005 threshold) in endmember 2
        f_true = np.array([0.60, 0.398, 0.002])
        y_ssa = E_ssa @ f_true

        f_est, _, _ = fcls_unmix_weathered_ssa(E_ssa, y_ssa, wv)

        assert f_est[2] == 0.0
        assert np.sum(f_est) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(f_est[:2], [0.60 / 0.998, 0.398 / 0.998], atol=5e-3)

    def test_huber_loss_robustness_to_channel_spikes(self, synthetic_endmembers):
        """Pseudo-Huber loss should resist isolated cosmic-ray / bad-channel spikes."""
        wv, E_ssa = synthetic_endmembers
        f_true = np.array([0.40, 0.40, 0.20])
        S_true = 0.15
        y_corrupted = np.exp(-S_true * (wv - 0.55)) * (E_ssa @ f_true)

        # Inject two large single-channel spikes
        y_corrupted[25] = 0.95
        y_corrupted[80] = 0.01

        f_est, S_est, _ = fcls_unmix_weathered_ssa(E_ssa, y_corrupted, wv, delta_huber=0.005)

        np.testing.assert_allclose(f_est, f_true, atol=0.02)
        assert S_est == pytest.approx(S_true, abs=0.02)

    def test_channel_weights_suppress_corrupted_region(self, synthetic_endmembers):
        """Zero-weighting a contaminated region (e.g., thermal tail > 2.0 µm) preserves fit accuracy."""
        wv, E_ssa = synthetic_endmembers
        f_true = np.array([0.30, 0.50, 0.20])
        S_true = 0.10
        y_ssa = np.exp(-S_true * (wv - 0.55)) * (E_ssa @ f_true)

        # Corrupt wavelengths > 2.0 µm with heavy thermal excess, then mask them with weights=0
        y_thermal = y_ssa.copy()
        y_thermal[wv > 2.0] += 0.35
        weights = np.where(wv > 2.0, 0.0, 1.0)

        f_est, S_est, _ = fcls_unmix_weathered_ssa(E_ssa, y_thermal, wv, weights=weights)

        np.testing.assert_allclose(f_est, f_true, atol=5e-3)
        assert S_est == pytest.approx(S_true, abs=5e-3)

    def test_blue_slope_negative_weathering_recovery(self, synthetic_endmembers):
        """Should accurately recover negative (blue) spectral slopes within [-0.15, 0.0]."""
        wv, E_ssa = synthetic_endmembers
        f_true = np.array([0.70, 0.30, 0.0])
        S_true = -0.10
        y_ssa = np.exp(-S_true * (wv - 0.55)) * (E_ssa @ f_true)

        f_est, S_est, _ = fcls_unmix_weathered_ssa(E_ssa, y_ssa, wv)

        np.testing.assert_allclose(f_est, f_true, atol=5e-3)
        assert S_est == pytest.approx(S_true, abs=5e-3)

class TestForwardWeatheredSsa:
    """Unit tests for the forward weathered SSA model."""

    def test_zero_slope_equals_linear_mixture(self, synthetic_endmembers):
        """When slope_S == 0.0, output must equal exact linear combination E_ssa @ f."""
        wv, E_ssa = synthetic_endmembers
        f = np.array([0.50, 0.30, 0.20])

        y_model = forward_weathered_ssa(E_ssa, f, wv, slope_S=0.0)
        np.testing.assert_allclose(y_model, E_ssa @ f, rtol=1e-12)

    def test_reference_wavelength_anchor_invariant(self, synthetic_endmembers):
        """At ref_wv (0.55 µm), exponential weathering factor is 1.0 regardless of slope_S."""
        wv = np.array([0.45, 0.55, 1.50, 2.40])
        E_ssa = np.array([
            [0.30, 0.50],
            [0.40, 0.60],
            [0.35, 0.55],
            [0.45, 0.65],
        ])
        f = np.array([0.5, 0.5])  # Unweathered value at 0.55 µm = 0.50

        for S in (-0.15, 0.0, 0.25, 1.20):
            y_model = forward_weathered_ssa(E_ssa, f, wv, slope_S=S, ref_wv=0.55)
            assert y_model[1] == pytest.approx(0.50, rel=1e-12)

    def test_round_trip_with_fcls_unmix(self, synthetic_endmembers):
        """Forward model -> FCLS unmix -> forward model should recover spectrum within SLSQP tolerance."""
        wv, E_ssa = synthetic_endmembers
        f_true = np.array([0.45, 0.35, 0.20])
        S_true = 0.24

        y_true = forward_weathered_ssa(E_ssa, f_true, wv, slope_S=S_true)
        f_est, S_est, _ = fcls_unmix_weathered_ssa(E_ssa, y_true, wv)
        y_reconstructed = forward_weathered_ssa(E_ssa, f_est, wv, slope_S=S_est)

        np.testing.assert_allclose(y_reconstructed, y_true, atol=1e-4)


    @pytest.mark.parametrize(
        "E, f, wv",
        [
            (np.ones((10, 3)), np.ones(2), np.ones(10)),       # Endmember mismatch
            (np.ones((10, 3)), np.ones(3), np.ones(8)),        # Channel mismatch
            (np.ones(10), np.ones(3), np.ones(10)),            # 1D E_ssa
            (np.ones((10, 3)), np.ones((3, 1)), np.ones(10)),  # 2D abundances
        ],
    )
    def test_shape_mismatch_raises_value_error(self, E, f, wv):
        """Incompatible shapes between E_ssa, abundances, and wv_vals must raise ValueError."""
        with pytest.raises(ValueError):
            forward_weathered_ssa(E, f, wv, slope_S=0.1)
