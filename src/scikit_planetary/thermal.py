"""Thermal emission modeling and spectral weighting for planetary bodies."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def calculate_thermal_emission_weights(
    helio_dist: float,
    albedo: float,
    wv_vals: ArrayLike,
) -> NDArray[np.floating]:
    """Compute per-wavelength down-weighting factors for thermal emission excess.

    Estimates the subsolar equilibrium temperature ``T_ss`` using the Near-Earth
    Asteroid Thermal Model (NEATM) approximation (beaming parameter ``eta = 1.20``,
    emissivity ``eps = 0.90``). When ``T_ss > 280 K``, wavelengths beyond 1.8 µm
    are progressively down-weighted to suppress thermal tail contamination in
    reflected-light spectral fitting.

    Parameters
    ----------
    helio_dist : float
        Heliocentric distance in astronomical units (AU). Non-finite or
        non-positive values default to ``1.0`` AU.
    albedo : float
        Bond or geometric albedo (dimensionless). Non-finite or non-positive
        values default to ``0.10``.
    wv_vals : array_like
        Wavelength grid in micrometers (µm).

    Returns
    -------
    ndarray
        Multiplicative weights in ``(0.0, 1.0]`` matching the shape of ``wv_vals``.
    """
    wv = np.asarray(wv_vals, dtype=float)

    if not np.isfinite(helio_dist) or helio_dist <= 0:
        helio_dist = 1.0
    if not np.isfinite(albedo) or albedo <= 0:
        albedo = 0.10
        
    S_0 = 1361.0
    sigma = 5.670374e-8
    eta = 1.20
    eps = 0.90
    
    T_ss = ((1.0 - albedo) * S_0 / (eta * eps * sigma * (helio_dist**2)))**0.25
    
    weights = np.ones_like(wv)
    if T_ss > 280.0:
        thermal_factor = (T_ss / 300.0)**4 * np.maximum(0.0, wv - 1.8)**2
        weights = 1.0 / (1.0 + 0.8 * thermal_factor)
        
    return weights
