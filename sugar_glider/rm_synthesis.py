"""Performs RM synthesis and gets the RMSF."""

import numpy as np

from sugar_glider import types


def matrix(
    phis: types.FaradayDepths,
    channels: types.Channels,
    weights: types.Channels,
) -> types.RMSynthesisMatrix:
    """Computes the discrete RM synthesis matrix.

    RM synthesis is linear; this matrix can be multiplied into the
    raw polarisation spectra to perform RM synthesis.

    F = P @ R

    Args:
        phis: Uniformly spaced Faraday depths at which to evaluate the matrix (rad m^-2).
        channels: Wavelengths of the observation channels (m).
        weights: Channel weights.

    Returns:
        RM synthesis matrix.
    """
    if weights.sum() <= 0:
        raise ValueError("Weights sum to <= 0")
    if weights.shape != channels.shape:
        raise ValueError("Weights and channels must have same shape")

    # Brentjens & de Bruyn (2005) eqs 36-38.
    # F ≈ K * P · exp(-2iϕ(λ^2 - λ_0^2))
    K = 1 / weights.sum()
    λ0_sq = K * weights @ (channels**2)
    # phis is (d,)
    # channels is (channels,)
    # M is (channels, d)
    M = np.asarray(
        weights[:, None] * np.exp(-2j * np.outer((channels**2 - λ0_sq), phis)),
        dtype=np.complex128,
    )
    return K * M
