"""Simulates Faraday spectra."""

import dataclasses

import numpy as np
import numpy.typing as npt

type FaradayDepths = npt.NDArray[np.floating]  # (d,)
type PerChannel = npt.NDArray[np.floating]  # (channels,)
type RMSynthesisMatrix = npt.NDArray[np.complexfloating]  # (channels, d)


@dataclasses.dataclass
class PolarisedSource:
    """Models an n-screen polarised radio source."""

    # Faraday depths for each screen (rad m^-2).
    peak_depths: npt.NDArray[np.floating]

    # Amplitudes of each screen (Jy beam^-1).
    amplitudes: npt.NDArray[np.complexfloating]

    # Noise level of the observation (Jy beam^-1).
    noise: float


def rm_synthesis_matrix(
    phis: FaradayDepths, channels: PerChannel, weights: PerChannel
) -> RMSynthesisMatrix:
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
        raise ValueError(f"Weights sum to <= 0")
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
