"""Trains classifiers."""

import dataclasses

import numpy as np
import numpy.typing as npt

from sugar_glider import rm_synthesis
from sugar_glider import types


@dataclasses.dataclass
class RawTrainingData:
    """Unextracted features and labels."""

    # Original FDFs.
    fdfs: npt.NDArray[np.complexfloating]

    # Complexity labels.
    labels: npt.NDArray[np.bool]


@dataclasses.dataclass
class TrainingData(RawTrainingData):
    """Extracted features and labels."""

    # Classifier features extracted from the FDFs.
    features: npt.NDArray[np.floating]


def template_fdfs(
    phis: types.FaradayDepths,
    channels: types.Channels,
    weights: types.Channels,
) -> npt.NDArray[np.floating]:
    """Generates template simple FDFs.

    Args:
        phis: Uniformly spaced Faraday depths to evaluate templates over (rad m^-2).
        channels: Wavelengths of the observation channels (m).
        weights: Channel weights.

    Returns:
        Template simple FDFs.
    """
    phi_min = phis[0]
    phi_max = phis[-1]
    phi_span = phi_max - phi_min
    double_phis = np.linspace(-phi_span, phi_span, len(phis) * 2 - 1)
    # This is a trick to make a simple, noiseless FDF (= the RMSF).
    template_fdf = abs(rm_synthesis.matrix(double_phis, channels, weights).sum(axis=0))
    # ...and this is a trick to roll that FDF across a range.
    return np.lib.stride_tricks.sliding_window_view(template_fdf, len(phis))[::-1]
