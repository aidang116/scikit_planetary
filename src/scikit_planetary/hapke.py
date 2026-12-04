"""Hapke radiative transfer conversions between reflectance and single-scattering albedo."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def reflectance_to_ssa(R: float | ArrayLike) -> float | NDArray[np.floating]:
    """Convert directional-hemispherical reflectance to single-scattering albedo (SSA).

    Uses Hapke's isotropic two-stream approximation (assuming unit backscattering
    and standard viewing geometry) to invert reflectance into single-scattering
    albedo ``w``.

    Parameters
    ----------
    R : float or array_like
        Reflectance factor(s), clipped to ``[0.0, 0.9999]`` for numerical stability.

    Returns
    -------
    float or ndarray
        Single-scattering albedo ``w`` in ``[0.0, 1.0)``.

    See Also
    --------
    ssa_to_reflectance : Inverse conversion from single-scattering albedo to reflectance.
    """
    R_clipped = np.clip(R, 0.0, 0.9999)
    gamma = (1.0 - R_clipped) / (1.0 + 2.0 * R_clipped)
    return 1.0 - gamma**2


def ssa_to_reflectance(w: float | ArrayLike) -> float | NDArray[np.floating]:
    """Convert single-scattering albedo (SSA) to directional-hemispherical reflectance.

    Uses Hapke's isotropic two-stream approximation to compute reflectance from
    single-scattering albedo ``w``.

    Parameters
    ----------
    w : float or array_like
        Single-scattering albedo(s), clipped to ``[0.0, 0.9999]``.

    Returns
    -------
    float or ndarray
        Reflectance factor(s) in ``[0.0, 1.0)``.

    See Also
    --------
    reflectance_to_ssa : Inverse conversion from reflectance to single-scattering albedo.
    """
    w_clipped = np.clip(w, 0.0, 0.9999)
    gamma = np.sqrt(np.maximum(0.0, 1.0 - w_clipped))
    return (1.0 - gamma) / (1.0 + 2.0 * gamma)
