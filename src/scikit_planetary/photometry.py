"""Photometric and phase-angle correction models for planetary surfaces."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def calculate_phase_reddening_coefficient(
    albedo: float | ArrayLike,
) -> float | NDArray[np.floating]:
    """Estimate the spectral phase-reddening slope coefficient from surface albedo.

    Clamps input surface albedo to ``[0.02, 0.60]`` and evaluates a logistic
    sigmoid curve transitioning from low phase-reddening coefficients on dark,
    primitive surfaces (~0.00012 / deg) to higher coefficients on brighter,
    silicate-rich surfaces (~0.00060 / deg), centered around an albedo of 0.09.

    Parameters
    ----------
    albedo : float or array_like
        Surface geometric or normal albedo (dimensionless).

    Returns
    -------
    float or ndarray
        Phase-reddening coefficient(s) bounded in ``[0.00012, 0.00060]``
        (typically in units of spectral slope change per degree of phase angle).
    """
    a_clamped = np.clip(albedo, 0.02, 0.60)
    return 0.00012 + (0.00048 / (1.0 + np.exp(-18.0 * (a_clamped - 0.09))))


def correct_phase_reddening(
    wv_vals: ArrayLike,
    y_norm: ArrayLike,
    phase_angle: float,
    albedo: float,
    ref_angle: float = 5.0,
    ref_wv: float = 0.55,
) -> NDArray[np.floating]:
    """Remove exponential spectral phase-reddening from a normalized reflectance spectrum.

    For observations taken at solar phase angles exceeding ``ref_angle``, estimates
    the albedo-dependent phase-reddening slope coefficient ``k_phase`` and applies
    the exponential continuum correction
    ``y_corr = y_norm * exp(-k_phase * (phase_angle - ref_angle) * (wv - ref_wv))``.
    Observations at or below ``ref_angle`` (or with non-finite phase angle) are
    returned unchanged.

    Parameters
    ----------
    wv_vals : array_like of shape (n_channels,)
        Wavelength grid in micrometers (µm).
    y_norm : array_like of shape (n_channels,)
        Normalized reflectance spectrum matching ``wv_vals``.
    phase_angle : float
        Solar phase angle at the time of observation in degrees.
    albedo : float
        Surface geometric or normal albedo (dimensionless).
    ref_angle : float, default=5.0
        Reference phase angle threshold in degrees below which no correction is applied.
    ref_wv : float, default=0.55
        Reference normalization wavelength in micrometers (µm) where the correction
        factor equals 1.0.

    Returns
    -------
    ndarray of shape (n_channels,)
        Phase-corrected reflectance spectrum.
    """
    wv = np.asarray(wv_vals, dtype=float)
    y = np.asarray(y_norm, dtype=float)

    if wv.shape != y.shape:
        raise ValueError("wv_vals and y_norm must have the same shape.")

    if np.isfinite(phase_angle) and phase_angle > ref_angle:
        k_phase = float(calculate_phase_reddening_coefficient(albedo))
        phase_slope_corr = k_phase * (phase_angle - ref_angle)
        phase_continuum = np.exp(-phase_slope_corr * (wv - ref_wv))
        return y * phase_continuum

    return y.copy()
