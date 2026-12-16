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
from ._array_utils import append_singleton_axes, pad_shape


@dataclass
class Source:
    """Describe a source shared by the supported simulation solvers.

    Attributes:
        type: Source type: ``point_source``, ``plane_wave``, ``gaussian_beam``,
            or ``custom``.
        position: Source position, including a polarization index for vector
            sources.
        amplitude: Source amplitude.
        source_values: Values for a custom source.
        shape: Extent of plane-wave or Gaussian-beam sources.
        origin: Origin used to construct extended sources.
        source_plane: Plane on which an extended source is defined.
        theta: Polar angle of an extended source.
        phi: Azimuthal angle of an extended source.
        alpha: Gaussian-beam aperture parameter.
        sigma: Gaussian-beam width parameter.
    """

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
        """Normalize source-plane ordering and infer whether the source is vectorial."""
        if self.source_plane is not None:
            self.source_plane = "".join(sorted(self.source_plane.lower()))
        self.vectorial = polarization_(self.position)

    def _validate_extended_source(
        self, source_name: str, shape: int | float | shape_like | None
    ) -> tuple[int | float | shape_like, str, str]:
        """Check fields required to generate an extended source."""
        if shape is None:
            raise ValueError(f"A {source_name} source requires a shape")
        if self.origin is None:
            raise ValueError(f"A {source_name} source requires an origin")
        if self.source_plane is None:
            raise ValueError(f"A {source_name} source requires a source plane")
        return shape, self.origin, self.source_plane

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
        """Build source data in the representation required by a solver.

        Args:
            wavelength: Wavelength in the solver's length units.
            pixel_size: Grid spacing in the solver's length units.
            n_size: Grid dimensions before boundary padding.
            roi: Slices locating the simulation domain inside padded grid data.
            backend: Array backend used to allocate the source.
            position: Optional position override.
            shape: Optional extent override for extended sources.
            solver: Solver name; WaveSimPro consumes raw values and position.

        Returns:
            A sparse source array, or source values and position for WaveSimPro.

        Raises:
            ValueError: If the source type or its required parameters are invalid.
            TypeError: If an ROI entry is not a slice.
        """
        position = self.position if position is None else position
        shape = self.shape if shape is None else shape

        if self.type == "point_source":
            source_values, source_position = point_source(
                position=position,
                pixel_size=pixel_size,
                amplitude=self.amplitude,
            )
        elif self.type == "plane_wave":
            shape, origin, source_plane = self._validate_extended_source("plane-wave", shape)
            source_values, source_position = plane_wave(
                shape=cast(shape_like, shape),
                origin=origin,
                position=position,
                source_plane=source_plane,
                pixel_size=pixel_size,
                amplitude=self.amplitude,
                theta=self.theta,
                phi=self.phi,
                wavelength=wavelength,
            )
        elif self.type == "gaussian_beam":
            shape, origin, source_plane = self._validate_extended_source("Gaussian-beam", shape)
            source_values, source_position = gaussian_beam(
                shape=cast(shape_like, shape),
                origin=origin,
                position=position,
                source_plane=source_plane,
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
            source_values = append_singleton_axes(self.source_values.copy(), 3)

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
        shape = pad_shape(tuple(n_size), 3)

        if self.vectorial:
            self.polarization = position[0]
            # Add polarization dimension to the following variables
            top_left = [0] + top_left
            shape = (3,) + shape

        if solver == "WaveSimOld":
            import wavesim_old

            data = [backend(source_values, dtype=np.complex64)]
            positions = [np.asarray(source_position) + np.asarray(top_left)]
            return wavesim_old.engine.SparseArray(data, at=positions, shape=shape)
        else:
            data = [backend.allocate(source_values)]
            positions = [np.asarray(source_position) + np.asarray(top_left)]
            return SparseArray(data, at=positions, shape=shape)
