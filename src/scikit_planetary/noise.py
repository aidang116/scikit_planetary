"""Noise estimation utilities for planetary reflectance and SSA spectra."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def calculate_channel_noise(
    ssa_matrix: ArrayLike,
    window_size: int = 5,
) -> NDArray[np.floating]:
    """Estimate per-channel spectral noise using a rolling standard deviation.

    Pads each spectrum along the wavelength axis using edge values and computes
    a moving-window standard deviation across adjacent spectral channels,
    enforcing a minimum noise floor to prevent division-by-zero or overfitting
    in flat spectral regions.

    Parameters
    ----------
    ssa_matrix : array_like of shape (n_channels, n_spectra)
        2D array of single-scattering albedo (SSA) or reflectance spectra,
        where rows correspond to spectral channels and columns to individual
        spectra.
    window_size : int, default=5
        Number of adjacent spectral channels included in the moving window.

    Returns
    -------
    ndarray of shape (n_channels, n_spectra)
        Estimated per-channel noise matrix matching the input shape.
    """
    mat = np.asarray(ssa_matrix, dtype=float)
    if mat.ndim != 2:
        raise ValueError("ssa_matrix must be a 2D array of shape (n_channels, n_spectra).")

    noise = np.zeros_like(mat)
    pad = window_size // 2
    for i in range(mat.shape[1]):
        spec = mat[:, i]
        padded = np.pad(spec, (pad, pad), mode='edge')
        moving_std = np.array([np.std(padded[j:j + window_size]) for j in range(len(spec))])
        noise[:, i] = np.maximum(moving_std, 0.002)
    return noise


def estimate_ar1_autocorrelation(
    residuals: ArrayLike,
    default_phi: float = 0.65,
    clip_bounds: tuple[float, float] = (-0.8, 0.8),
) -> float:
    """Estimate lag-1 autocorrelation coefficient from spectral fit residuals.

    Parameters
    ----------
    residuals : array_like of shape (n_channels,)
        1D array of spectral model residuals ordered by wavelength.
    default_phi : float, default=0.65
        Fallback autocorrelation coefficient returned when fewer than 3 channels
        are provided or correlation is undefined (e.g., constant zero residuals).
    clip_bounds : tuple of (float, float), default=(-0.8, 0.8)
        Lower and upper bounds applied to the estimated lag-1 correlation to
        preserve numerical stability in stationary AR(1) synthesis.

    Returns
    -------
    float
        Estimated lag-1 autocorrelation coefficient ``phi`` clipped to ``clip_bounds``.
    """
    res = np.asarray(residuals, dtype=float)
    if res.ndim != 1:
        raise ValueError("residuals must be a 1D array.")
    if res.size <= 2:
        return float(default_phi)

    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.corrcoef(res[:-1], res[1:])[0, 1]

    if np.isnan(phi):
        return float(default_phi)
    return float(np.clip(phi, clip_bounds[0], clip_bounds[1]))


def generate_ar1_noise(
    n_channels: int,
    sigma: float,
    phi: float = 0.65,
    rng: np.random.Generator | None = None,
) -> NDArray[np.floating]:
    """Generate stationary AR(1) correlated Gaussian noise across spectral channels.

    Synthesizes channel-correlated noise using
    ``x[t] = phi * x[t - 1] + sqrt(1 - phi**2) * eps[t]`` where ``eps ~ N(0, sigma)``,
    preserving marginal variance ``sigma**2`` across all channels.

    Parameters
    ----------
    n_channels : int
        Number of spectral channels to generate.
    sigma : float
        Marginal standard deviation of the noise process (non-negative).
    phi : float, default=0.65
        Lag-1 autocorrelation coefficient strictly inside ``(-1.0, 1.0)``.
    rng : numpy.random.Generator, optional
        Random number generator instance for reproducibility. Defaults to
        ``np.random.default_rng()``.

    Returns
    -------
    ndarray of shape (n_channels,)
        Simulated AR(1) spectral noise vector.
    """
    if n_channels <= 0:
        raise ValueError("n_channels must be a positive integer.")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative.")
    if not (-1.0 < phi < 1.0):
        raise ValueError("phi must be strictly between -1.0 and 1.0 for stationarity.")

    generator = np.random.default_rng() if rng is None else rng
    white_noise = generator.normal(0.0, sigma, size=n_channels)
    ar_noise = np.zeros(n_channels, dtype=float)
    ar_noise[0] = white_noise[0]

    innovation_scale = np.sqrt(1.0 - phi**2)
    for t in range(1, n_channels):
        ar_noise[t] = phi * ar_noise[t - 1] + innovation_scale * white_noise[t]

    return ar_noise
