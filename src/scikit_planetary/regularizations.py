"""Regularization and penalty functions for planetary spectrophotometric inversion."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def calculate_l1_sparsity_penalty(
    albedo: float | ArrayLike,
) -> float | NDArray[np.floating]:
    """Compute an albedo-dependent L1 sparsity penalty weight.

    Clamps input surface albedo to the physical range [0.02, 0.50] and applies
    an exponential decay curve that assigns stronger regularization to dark,
    low-albedo surfaces (where signal-to-noise is typically lower) and weaker
    regularization to brighter surfaces.

    Parameters
    ----------
    albedo : float or array_like
        Surface geometric or Bond albedo (dimensionless, typically 0.0 to 1.0).

    Returns
    -------
    float or ndarray
        L1 regularization weight(s) bounded roughly between 5.0e-5 and 1.63e-4.
    """
    a_clamped = np.clip(albedo, 0.02, 0.50)
    return 5e-5 + 1e-4 * np.exp(-12.0 * (a_clamped - 0.03))
