import numpy as np
import numpy.typing as npt


def rotX(phi: float) -> npt.NDArray[np.float64]:
    c = np.cos(phi)
    s = np.sin(phi)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rotY(theta: float) -> npt.NDArray[np.float64]:
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotZ(psi: float) -> npt.NDArray[np.float64]:
    c = np.cos(psi)
    s = np.sin(psi)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotXYZ(psi: float, theta: float, phi: float) -> npt.NDArray[np.float64]:
    return rotZ(psi) @ rotY(theta) @ rotX(phi)
