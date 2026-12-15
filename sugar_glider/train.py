"""Trains classifiers."""

import dataclasses

import numpy as np
import numpy.typing as npt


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
