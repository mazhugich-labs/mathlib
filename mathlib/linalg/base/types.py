from typing import Sequence

import numpy as np

ScalarLike = int | float
VectorLike = (
    Sequence[ScalarLike]
    | Sequence[Sequence[ScalarLike]]
    | np.ndarray[tuple[int] | tuple[int, int], np.dtype[np.integer | np.floating]]
)
