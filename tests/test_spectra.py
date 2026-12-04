import numpy as np
import pytest
from scikit_planetary.spectra import compute_band_parameters, sample_smoothed_band


class TestSampleSmoothedBand:
    """Unit tests for local median spectral sampling."""

    def test_exact_channel_and_median_spike_rejection(self):
        """Median window should reject single-channel noise spikes."""
        wv = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
        # Spike at 1.0 µm (value 9.9), neighbors are 0.4 and 0.6 -> median = 0.6
        spec = np.array([0.2, 0.4, 9.9, 0.6, 0.8])

        val = sample_smoothed_band(wv, spec, target_wv=1.0, half_window=1)
        assert isinstance(val, float)
        assert val == pytest.approx(0.6)

    def test_zero_half_window_returns_nearest_channel(self):
        """half_window=0 should return the exact nearest channel without smoothing."""
        wv = np.array([0.8, 1.0, 1.2])
        spec = np.array([0.2, 0.95, 0.5])

        assert sample_smoothed_band(wv, spec, target_wv=1.02, half_window=0) == pytest.approx(0.95)

    def test_array_boundary_clamping(self):
        """Sampling near the start or end of the wavelength array must clamp cleanly."""
        wv = np.array([0.5, 0.6, 0.7, 0.8])
        spec = np.array([0.1, 0.3, 0.5, 0.7])

        # Target at 0.5 µm (index 0), half_window=2 -> slice [0:3] = [0.1, 0.3, 0.5] -> median = 0.3
        assert sample_smoothed_band(wv, spec, target_wv=0.5, half_window=2) == pytest.approx(0.3)

        # Target at 0.8 µm (index 3), half_window=2 -> slice [1:4] = [0.3, 0.5, 0.7] -> median = 0.5
        assert sample_smoothed_band(wv, spec, target_wv=0.8, half_window=2) == pytest.approx(0.5)

    def test_accepts_python_lists(self):
        """Function should accept standard Python lists for wv_vals and spectrum."""
        val = sample_smoothed_band([0.7, 0.75, 0.8], [0.4, 0.5, 0.6], target_wv=0.75, half_window=1)
        assert val == pytest.approx(0.5)

    @pytest.mark.parametrize(
        "wv, spec, half_window",
        [
            (np.ones((2, 3)), np.ones(6), 1),        # 2D wv_vals
            (np.ones(5), np.ones(4), 1),             # Mismatched lengths
            (np.array([]), np.array([]), 1),         # Empty arrays
            (np.array([1.0, 2.0]), np.array([0.5, 0.5]), -1),  # Negative half_window
        ],
    )
    def test_invalid_inputs_raise_value_error(self, wv, spec, half_window):
        """Invalid dimensions, mismatched lengths, empty arrays, or negative window raise ValueError."""
        with pytest.raises(ValueError):
            sample_smoothed_band(wv, spec, target_wv=1.0, half_window=half_window)


class TestComputeBandParameters:
    """Unit tests for 1 µm and 2 µm absorption band depths and approximate BAR."""

    def test_flat_featureless_spectrum(self):
        """A flat spectrum has zero band depths and NaN BAR."""
        wv = np.linspace(0.5, 2.6, 211)
        spec = np.full_like(wv, 0.5)

        d1, d2, bar = compute_band_parameters(wv, spec, half_window=1)
        assert d1 == pytest.approx(0.0)
        assert d2 == pytest.approx(0.0)
        assert np.isnan(bar)

    def test_analytical_silicate_bands(self):
        """Verify exact depth_1, depth_2, and BAR against hand-calculated continua."""
        # Construct spectrum where anchors (0.75, 1.50, 2.40) all equal 1.0,
        # so cont_1 = 1.0 and cont_2 = 1.0.
        # Set 1.05 µm trough to 0.75 -> depth_1 = 0.25
        # Set 2.00 µm trough to 0.85 -> depth_2 = 0.15
        # Expected BAR = 0.15 / 0.25 = 0.60
        wv = np.array([0.75, 1.05, 1.50, 2.00, 2.40])
        spec = np.array([1.0, 0.75, 1.0, 0.85, 1.0])

        d1, d2, bar = compute_band_parameters(wv, spec, half_window=0)
        assert d1 == pytest.approx(0.25)
        assert d2 == pytest.approx(0.15)
        assert bar == pytest.approx(0.60)

    def test_sloped_continuum_interpolation(self):
        """Verify linear continuum interpolation across sloped spectra."""
        # Anchors: 0.75 -> 0.40, 1.50 -> 0.70, 2.40 -> 1.00
        # At 1.05 µm: t = (1.05 - 0.75) / (1.50 - 0.75) = 0.30 / 0.75 = 0.4
        # cont_1 = 0.40 + 0.4 * (0.70 - 0.40) = 0.52
        # If val_105 = 0.26 -> depth_1 = 1 - (0.26 / 0.52) = 0.50
        # At 2.00 µm: t = (2.00 - 1.50) / (2.40 - 1.50) = 0.50 / 0.90 = 5/9
        # cont_2 = 0.70 + (5/9) * (1.00 - 0.70) = 0.70 + 1/6 = 13/15 ≈ 0.8666667
        # If val_200 = 13/30 -> depth_2 = 1 - 0.5 = 0.50
        wv = np.array([0.75, 1.05, 1.50, 2.00, 2.40])
        spec = np.array([0.40, 0.26, 0.70, 13.0 / 30.0, 1.00])

        d1, d2, bar = compute_band_parameters(wv, spec, half_window=0)
        assert d1 == pytest.approx(0.50, rel=1e-12)
        assert d2 == pytest.approx(0.50, rel=1e-12)
        assert bar == pytest.approx(1.00, rel=1e-12)

    def test_negative_depths_clamped_to_zero(self):
        """Emission peaks above the continuum must clamp band depths to 0.0."""
        wv = np.array([0.75, 1.05, 1.50, 2.00, 2.40])
        spec = np.array([0.50, 0.80, 0.50, 0.90, 0.50])

        d1, d2, bar = compute_band_parameters(wv, spec, half_window=0)
        assert d1 == 0.0
        assert d2 == 0.0
        assert np.isnan(bar)

    def test_bar_nan_threshold_around_002(self):
        """BAR must return NaN when depth_1 <= 0.02 and finite above."""
        wv = np.array([0.75, 1.05, 1.50, 2.00, 2.40])

        # depth_1 = 0.015 (< 0.02) -> bar should be NaN
        spec_below_thresh = np.array([1.0, 0.985, 1.0, 0.90, 1.0])
        d1, d2, bar = compute_band_parameters(wv, spec_below_thresh, half_window=0)
        assert d1 == pytest.approx(0.015)
        assert np.isnan(bar)

        # depth_1 = 0.025 (> 0.02) -> bar should be 0.10 / 0.025 = 4.0
        spec_above_thresh = np.array([1.0, 0.975, 1.0, 0.90, 1.0])
        d1, d2, bar = compute_band_parameters(wv, spec_above_thresh, half_window=0)
        assert d1 == pytest.approx(0.025)
        assert d2 == pytest.approx(0.10)
        assert bar == pytest.approx(4.0)

    def test_zero_or_negative_continuum_handled_safely(self):
        """Zero continuum values must not cause ZeroDivisionError."""
        wv = np.array([0.75, 1.05, 1.50, 2.00, 2.40])
        spec = np.zeros(5)

        d1, d2, bar = compute_band_parameters(wv, spec, half_window=0)
        assert d1 == 0.0
        assert d2 == 0.0
        assert np.isnan(bar)
