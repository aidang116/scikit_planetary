"""Spectral unmixing and space-weathering inversion routines."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
import scipy.optimize as opt


def fcls_unmix_weathered_ssa(
    E_ssa: ArrayLike,
    y_ssa: ArrayLike,
    wv_vals: ArrayLike,
    weights: ArrayLike | None = None,
    l1_penalty: float = 1e-4,
    delta_huber: float = 0.005,
    n_starts: int = 5,
) -> tuple[NDArray[np.floating], float, float]:
    """Fully Constrained Least Squares (FCLS) unmixing with exponential space-weathering slope.

    Models an observed single-scattering albedo (SSA) spectrum as a non-negative,
    sum-to-one linear mixture of endmember SSA spectra attenuated by an exponential
    space-weathering continuum ``exp(-S * (wv - 0.55))``, solved via multi-start
    SLSQP optimization with a pseudo-Huber loss.

    Parameters
    ----------
    E_ssa : array_like of shape (n_channels, n_endmembers)
        Endmember single-scattering albedo matrix.
    y_ssa : array_like of shape (n_channels,)
        Observed target single-scattering albedo spectrum.
    wv_vals : array_like of shape (n_channels,)
        Wavelength grid in micrometers (µm).
    weights : array_like of shape (n_channels,), optional
        Per-channel objective weights (e.g., inverse variance or thermal weights).
        Defaults to uniform ones.
    l1_penalty : float, default=1e-4
        Sparsity regularization weight parameter (reserved/API-compatible).
    delta_huber : float, default=0.005
        Transition scale for the pseudo-Huber robust residual loss.
    n_starts : int, default=5
        Number of initial space-weathering slope starts (up to 5).

    Returns
    -------
    f : ndarray of shape (n_endmembers,)
        Normalized endmember abundance fractions summing to 1.0 (abundances
        below ``0.005`` are thresholded to zero and re-normalized).
    S_opt : float
        Optimal space-weathering slope parameter ``S`` in ``[-0.15, 1.50]``.
    fun : float
        Final objective function value at the best solution.
    """
    E = np.asarray(E_ssa, dtype=float)
    y = np.asarray(y_ssa, dtype=float)
    wv = np.asarray(wv_vals, dtype=float)

    n_endmembers = E.shape[1]
    w_shift = wv - 0.55
    
    if weights is None:
        w = np.ones_like(y)
    else:
        w = np.asarray(weights, dtype=float)
        
    def obj(params):
        f = params[:n_endmembers]
        S = params[n_endmembers]
        weathering_continuum = np.exp(-S * w_shift)
        y_model = weathering_continuum * (E @ f)
        r = y_model - y
        
        huber_r = (delta_huber ** 2) * (np.sqrt(1.0 + (r / delta_huber)**2) - 1.0)
        soft_sum_penalty = 10.0 * (np.sum(f) - 1.0)**2
        return np.sum(w * huber_r) + soft_sum_penalty
        
    bounds = [(0.0, 1.0) for _ in range(n_endmembers)] + [(-0.15, 1.50)]
    cons = ({'type': 'eq', 'fun': lambda p: np.sum(p[:n_endmembers]) - 1.0})
    
    best_res = None
    best_fun = np.inf
    
    s_inits = [-0.05, 0.0, 0.10, 0.30, 0.60]
    starts = [np.append(np.full(n_endmembers, 1.0 / n_endmembers), s_val) for s_val in s_inits[:n_starts]]
    
    for p0 in starts:
        res = opt.minimize(obj, p0, method='SLSQP', bounds=bounds, constraints=cons)
        if res.success and res.fun < best_fun:
            best_fun = res.fun
            best_res = res
            
    if best_res is not None:
        f = np.clip(best_res.x[:n_endmembers], 0, 1)
        f[f < 0.005] = 0.0
        f_sum = np.sum(f)
        if f_sum > 0:
            f /= f_sum
        S_opt = float(best_res.x[n_endmembers])
        return f, S_opt, float(best_res.fun)
    else:
        f0 = np.full(n_endmembers, 1.0 / n_endmembers)
        return f0, 0.0, float(np.sum(w * (E @ f0 - y)**2))


def forward_weathered_ssa(
    E_ssa: ArrayLike,
    abundances: ArrayLike,
    wv_vals: ArrayLike,
    slope_S: float,
    ref_wv: float = 0.55,
) -> NDArray[np.floating]:
    """Evaluate the exponential space-weathered linear SSA forward model.

    Computes the modeled single-scattering albedo spectrum
    ``y_model = exp(-slope_S * (wv_vals - ref_wv)) * (E_ssa @ abundances)``,
    matching the forward physics inverted by :func:`fcls_unmix_weathered_ssa`.

    Parameters
    ----------
    E_ssa : array_like of shape (n_channels, n_endmembers)
        Endmember single-scattering albedo matrix.
    abundances : array_like of shape (n_endmembers,)
        Endmember modal abundance fractions.
    wv_vals : array_like of shape (n_channels,)
        Wavelength grid in micrometers (µm).
    slope_S : float
        Exponential space-weathering slope parameter ``S``.
    ref_wv : float, default=0.55
        Reference normalization wavelength in micrometers (µm) where the
        weathering continuum equals 1.0.

    Returns
    -------
    ndarray of shape (n_channels,)
        Modeled single-scattering albedo spectrum.

    See Also
    --------
    fcls_unmix_weathered_ssa : Inverse solver estimating abundances and ``slope_S``.
    """
    E = np.asarray(E_ssa, dtype=float)
    f = np.asarray(abundances, dtype=float)
    wv = np.asarray(wv_vals, dtype=float)

    if E.ndim != 2 or f.ndim != 1 or wv.ndim != 1:
        raise ValueError("E_ssa must be 2D, and abundances and wv_vals must be 1D.")
    if E.shape[1] != f.shape[0]:
        raise ValueError("Number of endmembers in E_ssa must match length of abundances.")
    if E.shape[0] != wv.shape[0]:
        raise ValueError("Number of spectral channels in E_ssa must match length of wv_vals.")

    weathering_continuum = np.exp(-float(slope_S) * (wv - float(ref_wv)))
    return weathering_continuum * (E @ f)
