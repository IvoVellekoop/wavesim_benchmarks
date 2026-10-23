from __future__ import annotations

import numpy as np
from typing import Sequence, cast
from dataclasses import dataclass
from wavesim.engine.index_utils import shape_like
from wavesim.utilities.create_source import (
    point_source,
    plane_wave,
    gaussian_beam,
    polarization_,
)
from wavesim.engine import SparseArray
from wavesim.engine.array import Backend
from wavesim.engine import NumpyBackend


@dataclass
class Source:
    """Source class to hold source inputs and setup source based on
    each solver from WaveSim, MacroMax and Meep"""

    type: str
    position: Sequence[float]
    amplitude: complex = 1.0
    source_values: np.ndarray | None = None
    shape: int | float | shape_like | None = None
    origin: str | None = None
    source_plane: str | None = None
    theta: float | None = None
    phi: float | None = None
    alpha: float | None = None
    sigma: float | None = None

    def __post_init__(self):
        if self.source_plane is not None:
            self.source_plane = "".join(sorted(self.source_plane.lower()))
        self.vectorial = polarization_(self.position)

    def generate_source(
        self,
        wavelength: float,
        pixel_size: float,
        n_size: shape_like,
        roi: Sequence[slice],
        backend: Backend = NumpyBackend(np.float32),
        position: Sequence[float] | None = None,
        shape: int | float | shape_like | None = None,
        solver: str | None = None,
    ):
        position = self.position if position is None else position
        shape = self.shape if shape is None else shape

        if self.type == "point_source":
            source_values, source_position = point_source(
                position=position,
                pixel_size=pixel_size,
                amplitude=self.amplitude,
            )
        elif self.type == "plane_wave":
            if shape is None:
                raise ValueError("A plane-wave source requires a shape")
            if self.origin is None:
                raise ValueError("A plane-wave source requires an origin")
            if self.source_plane is None:
                raise ValueError("A plane-wave source requires a source plane")
            source_values, source_position = plane_wave(
                shape=cast(shape_like, shape),
                origin=self.origin,
                position=position,
                source_plane=self.source_plane,
                pixel_size=pixel_size,
                amplitude=self.amplitude,
                theta=self.theta,
                phi=self.phi,
                wavelength=wavelength,
            )
        elif self.type == "gaussian_beam":
            if shape is None:
                raise ValueError("A Gaussian-beam source requires a shape")
            if self.origin is None:
                raise ValueError("A Gaussian-beam source requires an origin")
            if self.source_plane is None:
                raise ValueError("A Gaussian-beam source requires a source plane")
            source_values, source_position = gaussian_beam(
                shape=cast(shape_like, shape),
                origin=self.origin,
                position=position,
                source_plane=self.source_plane,
                pixel_size=pixel_size,
                amplitude=self.amplitude,
                theta=self.theta,
                phi=self.phi,
                wavelength=wavelength,
                alpha=3 if self.alpha is None else self.alpha,
                sigma=self.sigma,
            )
        elif self.type == "custom":
            assert (
                self.source_values is not None
            ), "For a custom source, input a source array to the source_values argument"
            source_values = self.source_values.copy()

            for _ in range(3 - source_values.ndim):
                source_values = np.expand_dims(source_values, axis=-1)

            if self.vectorial and source_values.ndim != 4:
                source_values = np.expand_dims(source_values, axis=0)

            # assert self.source_values.shape == n_size  # not necessarily

            source_position = np.asarray(position)
            source_position[self.vectorial :] = source_position[self.vectorial :] / pixel_size
            source_position = tuple(source_position.astype(int))
        else:
            raise ValueError(
                f"Source type should be in ['point_source', 'plane_wave', 'gaussian_beam', 'custom']. Invalid type: {self.type}"
            )

        # If the solver is WaveSimPro, return the source values and position directly, otherwise create a SparseArray for the sources
        if solver == "WaveSimPro":
            return source_values, source_position

        # Create a SparseArray for the sources
        top_left = []
        for roi_slice in roi:
            if not isinstance(roi_slice, slice):
                raise TypeError(f"ROI entries must be slices, got {type(roi_slice).__name__}")
            top_left.append(roi_slice.start)
        shape = tuple(n_size)
        for _ in range(3 - len(shape)):
            shape += (1,)

        if self.vectorial:
            self.polarization = position[0]
            # Add polarization dimension to the following variables
            top_left = [0] + top_left
            shape = (3,) + shape

        data = [backend.allocate(source_values)]
        # data = [factory(source_values, dtype=np.complex64)]  # with wavesim_old (then also import SparseArray from wavesim_old?)
        positions = [np.asarray(source_position) + np.asarray(top_left)]
        return SparseArray(data, at=positions, shape=shape)
