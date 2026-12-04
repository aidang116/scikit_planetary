"""Spectral sampling, smoothing, and diagnostic band parameter utilities."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def sample_smoothed_band(
    wv_vals: ArrayLike,
    spectrum: ArrayLike,
    target_wv: float,
    half_window: int = 1,
) -> float:
    """Sample a spectrum at a target wavelength using a local median filter.

    Finds the nearest channel to ``target_wv`` and computes the median across
    ``[idx - half_window, idx + half_window]`` (clamped to array bounds) to
    reduce single-channel noise spikes when measuring band depths or slopes.

    Parameters
    ----------
    wv_vals : array_like
        1D array of wavelengths (e.g., in micrometers).
    spectrum : array_like
        1D array of reflectance or single-scattering albedo values matching
        ``wv_vals``.
    target_wv : float
        Target wavelength at which to sample the spectrum.
    half_window : int, default=1
        Number of neighboring channels on each side of the nearest channel to
        include in the median (``half_window=1`` uses a 3-channel window).

    Returns
    -------
    float
        Median spectral value around ``target_wv``.
    """
    wv_arr = np.asarray(wv_vals, dtype=float)
    spec_arr = np.asarray(spectrum, dtype=float)

    if wv_arr.ndim != 1 or spec_arr.ndim != 1 or wv_arr.shape != spec_arr.shape:
        raise ValueError("wv_vals and spectrum must be 1D arrays of the same length.")
    if wv_arr.size == 0:
        raise ValueError("wv_vals and spectrum must not be empty.")
    if half_window < 0:
        raise ValueError("half_window must be a non-negative integer.")

    idx = int(np.argmin(np.abs(wv_arr - target_wv)))
    start_idx = max(0, idx - half_window)
    end_idx = min(len(wv_arr), idx + half_window + 1)
    return float(np.median(spec_arr[start_idx:end_idx]))


def compute_band_parameters(
    wv_vals: ArrayLike,
    y_norm: ArrayLike,
    half_window: int = 1,
) -> tuple[float, float, float]:
    """Compute 1 µm and 2 µm silicate absorption band depths and approximate BAR.

    Estimates linear continua across the 1 µm (0.75–1.50 µm) and 2 µm
    (1.50–2.40 µm) absorption features using median-smoothed anchor points,
    computes relative band depths at 1.05 µm and 2.00 µm, and returns the
    approximate Band Area Ratio (``depth_2 / depth_1``).

    Parameters
    ----------
    wv_vals : array_like
        1D array of wavelengths in micrometers (µm).
    y_norm : array_like
        1D array of normalized reflectance values matching ``wv_vals``.
    half_window : int, default=1
        Half-width of the local median filter window used at each anchor and
        band-center wavelength.

    Returns
    -------
    depth_1 : float
        Relative band depth near 1.05 µm (``>= 0.0``).
    depth_2 : float
        Relative band depth near 2.00 µm (``>= 0.0``).
    bar_approx : float
        Approximate Band Area Ratio (``depth_2 / depth_1``), or ``np.nan`` if
        ``depth_1 <= 0.02``.
    """
    val_075 = sample_smoothed_band(wv_vals, y_norm, 0.75, half_window=half_window)
    val_150 = sample_smoothed_band(wv_vals, y_norm, 1.50, half_window=half_window)
    val_240 = sample_smoothed_band(wv_vals, y_norm, 2.40, half_window=half_window)
    val_105 = sample_smoothed_band(wv_vals, y_norm, 1.05, half_window=half_window)
    val_200 = sample_smoothed_band(wv_vals, y_norm, 2.00, half_window=half_window)

    cont_1 = float(np.interp(1.05, [0.75, 1.50], [val_075, val_150]))
    cont_2 = float(np.interp(2.00, [1.50, 2.40], [val_150, val_240]))

    depth_1 = max(0.0, 1.0 - (val_105 / cont_1)) if cont_1 > 0 else 0.0
    depth_2 = max(0.0, 1.0 - (val_200 / cont_2)) if cont_2 > 0 else 0.0

    bar_approx = (depth_2 / depth_1) if depth_1 > 0.02 else float(np.nan)
    return depth_1, depth_2, bar_approx