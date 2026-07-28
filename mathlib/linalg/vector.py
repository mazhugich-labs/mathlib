from abc import ABC, abstractmethod
from types import NotImplementedType
from typing import Any, ClassVar, Self, Sequence

import numpy as np
import numpy.typing as npt

from mathlib.linalg.base.types import ScalarLike, VectorLike
from mathlib.linalg.base.argcheck import asVector, tryAsVector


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


class _Vector(ABC):
    __array_priority__ = 1000

    _DIM: ClassVar[int]

    def __init__(
        self,
        data: VectorLike,
        *,
        dtype: npt.DTypeLike = np.float64,
    ) -> None:
        self._data = asVector(data, dim=self.dim, dtype=dtype)

    def _mul_impl(self, other: ScalarLike) -> Self:
        return self.__class__(other * self._data, dtype=self.dtype)

    def mul(self, other: ScalarLike) -> Self:
        if isinstance(other, ScalarLike):  # type: ignore
            return self._mul_impl(other)

        raise TypeError(
            "unsupported operand type(s) for *: "
            f"'{self.__class__.__name__}' and '{other.__class__.__name__}'"
        )

    def __mul__(self, other: ScalarLike) -> Self | NotImplementedType:
        if isinstance(other, ScalarLike):  # type: ignore
            return self._mul_impl(other)

        return NotImplemented

    def __rmul__(self, other: ScalarLike) -> Self | NotImplementedType:
        return self * other

    def _div_impl(self, other: ScalarLike) -> Self:
        if np.isclose(other, 0):
            raise ZeroDivisionError("cannot divide by zero")

        return self.__class__(self._data / other, dtype=self.dtype)

    def div(self, other: ScalarLike) -> Self:
        if isinstance(other, ScalarLike):  # type: ignore
            return self._div_impl(other)

        raise TypeError(
            "unsupported operand type(s) for /: "
            f"'{self.__class__.__name__}' and '{other.__class__.__name__}'"
        )

    def __truediv__(self, other: ScalarLike) -> Self | NotImplementedType:
        if isinstance(other, ScalarLike):  # type: ignore
            return self._div_impl(other)

        return NotImplemented

    def __rtruediv__(self, _) -> NotImplementedType:
        return NotImplemented

    def _add_impl(self, other: np.ndarray) -> Self:
        return self.__class__(self._data + other, dtype=self.dtype)

    def add(self, other: Self | VectorLike) -> Self:
        if isinstance(other, self.__class__):
            return self._add_impl(other.data)

        if isinstance(other, Sequence | np.ndarray):
            arg = asVector(other, dim=self.dim, dtype=self.dtype)

            return self._add_impl(arg)

        raise TypeError(
            "unsupported operand type(s) for +: "
            f"'{self.__class__.__name__}' and '{other.__class__.__name__}'",
        )

    def __add__(self, other: Self | VectorLike) -> Self | NotImplementedType:
        if isinstance(other, self.__class__):
            return self._add_impl(other.data)

        if isinstance(other, Sequence | np.ndarray):
            arg = tryAsVector(other, dim=self.dim, dtype=self.dtype)
            if arg is not None:
                return self._add_impl(arg)

        return NotImplemented

    def __radd__(self, other: Self | VectorLike) -> Self | NotImplementedType:
        return self + other

    def _sub_impl(self, other: np.ndarray) -> Self:
        return self.__class__(self._data - other, dtype=self.dtype)

    def sub(self, other: Self | VectorLike) -> Self:
        if isinstance(other, self.__class__):
            return self._sub_impl(other.data)

        if isinstance(other, Sequence | np.ndarray):
            arg = asVector(other, dim=self.dim, dtype=self.dtype)

            return self._sub_impl(arg)

        raise TypeError(
            "unsupported operand type(s) for -: "
            f"'{self.__class__.__name__}' and '{other.__class__.__name__}'",
        )

    def __sub__(self, other: Self | VectorLike) -> Self | NotImplementedType:
        if isinstance(other, self.__class__):
            return self._sub_impl(other.data)

        if isinstance(other, Sequence | np.ndarray):
            arg = tryAsVector(other, dim=self.dim, dtype=self.dtype)
            if arg is not None:
                return self._sub_impl(arg)

        return NotImplemented

    def __rsub__(self, other: Self | VectorLike) -> Self | NotImplementedType:
        return -self + other

    def _dot_impl(self, other: np.ndarray) -> ScalarLike:
        return np.dot(self.data, other)

    def dot(self, other: Self | VectorLike) -> ScalarLike:
        if isinstance(other, self.__class__):
            return self._dot_impl(other.data)

        if isinstance(other, Sequence | npt.NDArray):
            arg = asVector(other, dim=self.dim, dtype=self.dtype)

            return self._dot_impl(arg)

        raise TypeError(
            "unsupported operand type(s) for @: "
            f"'{self.__class__.__name__}' and '{other.__class__.__name__}'",
        )

    def __matmul__(self, other: Self | VectorLike) -> ScalarLike | NotImplementedType:
        if isinstance(other, self.__class__):
            return self._dot_impl(other.data)

        if isinstance(other, Sequence | np.ndarray):
            arg = tryAsVector(other, dim=self.dim, dtype=self.dtype)
            if arg is not None:
                return self._dot_impl(arg)

        return NotImplemented

    def __rmatmul__(self, other: Self | VectorLike) -> ScalarLike | NotImplementedType:
        return self @ other

    @abstractmethod
    def _cross_impl(self, other: np.ndarray) -> Any:
        pass

    @abstractmethod
    def _rcross_impl(self, other: np.ndarray) -> Any:
        pass

    def cross(self, other: Self | VectorLike) -> ScalarLike | Self:
        if isinstance(other, self.__class__):
            return self._cross_impl(other.data)

        if isinstance(other, Sequence | np.ndarray):
            arg = asVector(other, dim=self.dim, dtype=self.dtype)

            return self._cross_impl(arg)

        raise TypeError(
            "unsupported operand type(s) for ^: "
            f"'{self.__class__.__name__}' and '{other.__class__.__name__}'",
        )

    def __xor__(self, other: Self | VectorLike) -> ScalarLike | Self:
        if isinstance(other, self.__class__):
            return self._cross_impl(other.data)

        if isinstance(other, Sequence | np.ndarray):
            arg = tryAsVector(other, dim=self.dim, dtype=self.dtype)
            if arg is not None:
                return self._cross_impl(arg)

        return NotImplemented

    def __rxor__(self, other: Self | VectorLike) -> ScalarLike:
        if isinstance(other, self.__class__):
            return self._rcross_impl(other.data)

        if isinstance(other, Sequence | np.ndarray):
            arg = tryAsVector(other, dim=self.dim, dtype=self.dtype)
            if arg is not None:
                return self._rcross_impl(arg)

        return NotImplemented

    def _add_inv_impl(self) -> Self:
        return self.__class__(-self._data, dtype=self.dtype)

    def add_inv(self) -> Self:
        return self._add_inv_impl()

    def __neg__(self) -> Self:
        return self._add_inv_impl()

    @property
    def norm(self) -> ScalarLike:
        """Vector norm"""

        return np.linalg.norm(self._data)

    def normalized(self) -> Self:
        """Vector normalized"""

        norm = self.norm
        if np.isclose(norm, 0):
            raise ValueError("cannot normalize null vector")

        return self.__class__(self._data / norm, dtype=self.dtype)

    def __repr__(self) -> str:
        """Vector's string representation"""

        return f"{self.__class__.__name__}({self._data.tolist()}, dtype={self.dtype})"

    @property
    def dim(self) -> int:
        return self._DIM

    @property
    def data(self) -> np.ndarray:
        """Vector's data"""

        return self._data

    @property
    def dtype(self) -> npt.DTypeLike:
        """Vector's data type"""

        return self._data.dtype


class Vector2(_Vector):
    _DIM = 2

    def _cross_impl(self, other: np.ndarray) -> ScalarLike:
        return self._data[0] * other[1] - self._data[1] * other[0]

    def _rcross_impl(self, other: np.ndarray) -> ScalarLike:
        return self._data[1] * other[0] - self._data[0] * other[1]


class Vector3(_Vector):
    _DIM = 3

    def _cross_impl(self, other: np.ndarray) -> Self:
        return self.__class__(np.cross(self._data, other))

    def _rcross_impl(self, other: np.ndarray) -> Self:
        return self.__class__(np.cross(other, self._data))
