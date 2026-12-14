"""Simulates Faraday spectra."""

import dataclasses
from typing import Self

import numpy as np
import numpy.typing as npt

type FaradayDepths = npt.NDArray[np.floating]  # (d,)
type PerFaradayDepth = npt.NDArray[np.complexfloating]  # (n, d)
type Channels = npt.NDArray[np.floating]  # (channels,)
type PerChannel = npt.NDArray[np.complexfloating]  # (n, channels)
type RMSynthesisMatrix = npt.NDArray[np.complexfloating]  # (channels, d)


@dataclasses.dataclass
class PolarisedSources:
    """Models n k-screen polarised radio sources."""

    # Faraday depths for each screen (rad m^-2).
    # n x k
    peak_depths: npt.NDArray[np.floating]

    # Amplitudes of each screen (Jy beam^-1).
    # n x k
    amplitudes: npt.NDArray[np.complexfloating]

    # Per-Stokes noise level of the observation (Jy beam^-1).
    # n
    noise: npt.NDArray[np.floating]

    def __len__(self):
        return self.peak_depths.shape[0]

    def __post_init__(self):
        if self.peak_depths.shape != self.amplitudes.shape:
            raise ValueError("peak_depths and amplitudes must have same shape")

        if len(self.peak_depths.shape) != 2:
            raise ValueError("peak_depths must have dimension 2")

        if len(self.noise.shape) != 1:
            raise ValueError("noise must have dimension 1")

        if np.any(self.noise < 0):
            raise ValueError("noise must be >= 0")

        if self.peak_depths.shape[0] != self.noise.shape[0]:
            raise ValueError("noise and peak_depths must have same number of entries")


@dataclasses.dataclass
class FloatRange:
    """A range of floats."""

    min: float
    max: float

    def __post_init__(self):
        if self.min > self.max:
            raise ValueError("min must not be greater than max")

    def sample(
        self, shape: tuple[int, ...], rng: np.random.RandomState
    ) -> npt.NDArray[np.floating]:
        """Samples uniformly from the range."""
        return rng.uniform(self.min, self.max, shape)


@dataclasses.dataclass
class NonNegativeFloatRange(FloatRange):
    """A range of non-negative floats."""

    def __post_init__(self):
        super().__post_init__()
        if self.min < 0:
            raise ValueError("min must be non-negative")


@dataclasses.dataclass
class ComplexRange:
    """A range of complex values with any angles allowed."""

    min_modulus: float
    max_modulus: float

    def __post_init__(self):
        if self.min_modulus < 0:
            raise ValueError("min_modulus must be non-negative")

        if self.min_modulus > self.max_modulus:
            raise ValueError("min_modulus must not be greater than max_modulus")

    def sample(
        self, shape: tuple[int, ...], rng: np.random.RandomState
    ) -> npt.NDArray[np.complexfloating]:
        """Samples uniformly w.r.t. the modulus from the range."""
        return np.asarray(
            rng.uniform(self.min_modulus, self.max_modulus, size=shape)
            * np.exp(1j * rng.uniform(0, np.pi * 2, size=shape)),
            dtype=np.complex128,
        )


@dataclasses.dataclass
class PolarisedSourceModel:
    """Generates polarised sources following the given model."""

    # Range of valid Faraday depths.
    depth_range: FloatRange

    # Range of valid amplitudes.
    amplitude_range: ComplexRange

    # Range of valid noises.
    noise_range: NonNegativeFloatRange

    # Number of Faraday screens.
    screens: int

    @classmethod
    def from_config(cls, config: dict[str, float | int], screens: int) -> Self:
        """Builds a model from a config dict."""
        return cls(
            depth_range=FloatRange(
                config["min_faraday_depth"], config["max_faraday_depth"]
            ),
            amplitude_range=ComplexRange(
                config["min_screen_amplitude"], config["max_screen_amplitude"]
            ),
            noise_range=NonNegativeFloatRange(config["min_noise"], config["max_noise"]),
            screens=screens,
        )

    def sample(self, n: int, rng: np.random.RandomState) -> PolarisedSources:
        """Draws n random polarised sources."""
        if n < 0:
            raise ValueError("n must be non-negative")

        return PolarisedSources(
            peak_depths=self.depth_range.sample((n, self.screens), rng),
            amplitudes=self.amplitude_range.sample((n, self.screens), rng),
            noise=self.noise_range.sample((n,), rng),
        )

    def __post_init__(self):
        if self.screens < 0:
            raise ValueError("Must have non-negative screens")


def simulate_spectra(
    sources: PolarisedSources, channels: Channels, rng: np.random.RandomState
) -> PerChannel:
    """Simulates the polarisation spectra of sources.

    Args:
        sources: The polarised source models. Must all have the same number of screens.
        channels: The wavelengths of the channels (m).
        rng: RandomState from which to draw noise.

    Returns:
        The polarisation spectra.
    """
    if len(channels.shape) != 1:
        raise ValueError("channels must have dimension 1")

    n = len(sources)
    c = channels.shape[0]
    if not sources:
        return np.full((0, c), 0j)

    spectra = np.zeros((n, c), dtype=np.complex128)
    n_components = sources.peak_depths.shape[1]

    channels_sq = channels**2
    for component in range(n_components):
        spectra += sources.amplitudes[:, component, None] * np.exp(
            2j * sources.peak_depths[:, component, None] * channels_sq[None, :]
        )
    return (
        spectra
        + rng.normal(scale=sources.noise[:, None], size=spectra.shape)
        + 1j * rng.normal(scale=sources.noise[:, None], size=spectra.shape)
    )


def rm_synthesis_matrix(
    phis: FaradayDepths,
    channels: Channels,
    weights: Channels,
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
