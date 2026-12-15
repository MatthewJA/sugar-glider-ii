"""Types used in this project."""

import numpy as np
import numpy.typing as npt

type FaradayDepths = npt.NDArray[np.floating]  # (d,)
type PerFaradayDepth = npt.NDArray[np.complexfloating]  # (n, d)
type Channels = npt.NDArray[np.floating]  # (channels,)
type PerChannel = npt.NDArray[np.complexfloating]  # (n, channels)
type RMSynthesisMatrix = npt.NDArray[np.complexfloating]  # (channels, d)
