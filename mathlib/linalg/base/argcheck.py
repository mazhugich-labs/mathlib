from typing import Any

import numpy as np
import numpy.typing as npt


def asVector(
    data: Any,
    *,
    dim: int | None = None,
    dtype: npt.DTypeLike = np.float64,
) -> np.ndarray:
    v_data = np.asarray(data, dtype=dtype)

    if v_data.ndim > 2:
        raise ValueError(f"expected a vector, got shape {v_data.shape}")

    if v_data.ndim == 2:
        if 1 not in v_data.shape:
            raise ValueError(f"expected a row/column vector, got shape {v_data.shape}")

        v_data = v_data.reshape(-1)

    if dim is not None and v_data.size != dim:
        raise ValueError(f"expected vector length {dim}, got {v_data.size}")

    return v_data


def tryAsVector(
    data: Any,
    *,
    dim: int | None = None,
    dtype: npt.DTypeLike = np.float64,
) -> np.ndarray | None:
    try:
        return asVector(data, dim=dim, dtype=dtype)
    except ValueError:
        return None
