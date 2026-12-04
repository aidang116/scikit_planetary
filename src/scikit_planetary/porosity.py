"""Physical property and bulk grain density utilities for planetary materials."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def calculate_grain_density(
    volume_fractions: ArrayLike,
    endmember_densities: ArrayLike,
) -> float:
    """Compute effective mineral grain density from volume fractions and endmember densities.

    Converts modal volume fractions ``f_i`` and endmember mineral densities
    ``rho_i`` into normalized mass fractions ``w_i`` and evaluates the
    harmonic-mean bulk grain density ``1.0 / sum(w_i / rho_i)`` (mathematically
    equivalent to the volume-weighted average ``sum(f_i * rho_i)`` when
    ``sum(f_i) == 1``).

    Parameters
    ----------
    volume_fractions : array_like of shape (n_endmembers,)
        Modal volume or areal abundance fractions ``f_i`` (non-negative,
        typically summing to 1.0).
    endmember_densities : array_like of shape (n_endmembers,)
        Endmember mineral grain densities in g/cm^3 (strictly positive).

    Returns
    -------
    float
        Effective bulk grain density in g/cm^3, or ``np.nan`` if inputs are
        invalid or total mass is non-positive.
    """
    f = np.asarray(volume_fractions, dtype=float)
    rho = np.asarray(endmember_densities, dtype=float)

    if f.ndim != 1 or rho.ndim != 1 or f.shape != rho.shape or f.size == 0:
        raise ValueError("volume_fractions and endmember_densities must be non-empty 1D arrays of equal length.")
    if np.any(~np.isfinite(f)) or np.any(~np.isfinite(rho)):
        return float(np.nan)
    if np.any(f < 0.0) or np.any(rho <= 0.0):
        raise ValueError("volume_fractions must be non-negative and endmember_densities must be strictly positive.")

    mass_weights_unnorm = f * rho
    total_mass = np.sum(mass_weights_unnorm)
    if total_mass <= 0.0:
        return float(np.nan)

    w = mass_weights_unnorm / total_mass
    return float(1.0 / np.sum(w / rho))


def calculate_macroporosity(
    rho_bulk: float | ArrayLike,
    rho_grain: float | ArrayLike,
) -> float | NDArray[np.floating]:
    """Compute macroporosity from bulk density and grain density.

    Evaluates ``P = 1.0 - (rho_bulk / rho_grain)``. Returns ``np.nan`` where
    inputs are non-finite, non-positive, or unphysical (``rho_bulk > rho_grain``).

    Parameters
    ----------
    rho_bulk : float or array_like
        Observed bulk density in g/cm^3.
    rho_grain : float or array_like
        Mineral grain density in g/cm^3.

    Returns
    -------
    float or ndarray
        Macroporosity in ``[0.0, 1.0)``, or ``np.nan`` where unconstrained or invalid.
    """
    is_scalar = np.ndim(rho_bulk) == 0 and np.ndim(rho_grain) == 0
    rb = np.asarray(rho_bulk, dtype=float)
    rg = np.asarray(rho_grain, dtype=float)

    valid = np.isfinite(rb) & np.isfinite(rg) & (rb > 0.0) & (rg > 0.0) & (rb <= rg)
    with np.errstate(divide="ignore", invalid="ignore"):
        porosity = np.where(valid, 1.0 - (rb / rg), np.nan)

    return float(porosity) if is_scalar else porosity
