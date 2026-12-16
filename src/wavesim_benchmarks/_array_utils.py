import numpy as np


def append_singleton_axes(array: np.ndarray, target_ndim: int) -> np.ndarray:
    """Append singleton dimensions until an array reaches the requested rank."""
    return array.reshape(array.shape + (1,) * max(0, target_ndim - array.ndim))


def pad_shape(shape: tuple[int, ...], target_ndim: int) -> tuple[int, ...]:
    """Append singleton dimensions to a shape until it reaches the requested rank."""
    return shape + (1,) * max(0, target_ndim - len(shape))
