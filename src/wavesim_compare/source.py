import meep as mp
import numpy as np
from typing import Sequence
from dataclasses import dataclass
from wavesim.engine.index_utils import shape_like
from wavesim.utilities.create_source import (
    point_source,
    plane_wave,
    gaussian_beam,
    check_source_parameters,
    polarization_,
)
from wavesim.engine import SparseArray
from wavesim.engine.array import Backend
from .utilities import um

mp.verbosity(0)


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
        self.component = mp.Ex

    def generate_source(
        self,
        wavelength: float,
        pixel_size: float,
        n_size: shape_like,
        backend: Backend,
        roi: shape_like,
        position: Sequence[float] | None = None,
        shape: int | float | shape_like | None = None,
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
            source_values, source_position = plane_wave(
                shape=shape,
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
            source_values, source_position = gaussian_beam(
                shape=shape,
                origin=self.origin,
                position=position,
                source_plane=self.source_plane,
                pixel_size=pixel_size,
                amplitude=self.amplitude,
                theta=self.theta,
                phi=self.phi,
                wavelength=wavelength,
                alpha=self.alpha,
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

        # Create a SparseArray for the sources
        top_left = [s.start for s in roi]
        shape = n_size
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

    def generate_source_macromax(
        self,
        wavelength: float,
        pixel_size: float,
        n_size: shape_like,
        backend: Backend,
        roi: shape_like,
    ):
        position = np.asarray(self.position)
        position[self.vectorial :] = position[self.vectorial :] * um
        shape = np.array(self.shape) * um if self.shape is not None else self.shape
        return self.generate_source(wavelength, pixel_size, n_size, backend, roi, position, shape).gather().squeeze()

    def generate_source_meep(
        self,
        wavelength: float,
        pixel_size: float,
        n_size: np.ndarray,
        position: Sequence[float] | None = None,
        shape: int | float | shape_like | None = None,
    ):

        sim_size = n_size * pixel_size

        p = self.position[0] if self.vectorial else None
        position = np.asarray(self.position) if position is None else np.asarray(position)
        # shape = np.asarray(self.shape) if shape is None else np.asarray(shape)
        if shape is None:
            if self.shape is None:
                if self.source_values is not None:
                    shape = np.asarray(self.source_values.shape) * pixel_size
            else:
                shape = np.asarray(self.shape)
        else:
            shape = np.asarray(shape)

        check_source_parameters(position=position, shape=self.shape, source_plane=self.source_plane)

        if self.type == "point_source":
            return [
                mp.Source(
                    mp.GaussianSource(frequency=1 / wavelength, width=1),  # frequency in  micrometer^{-1} (μm^{-1})
                    component=mp.Ex,  # electric field component
                    center=mp.Vector3(sim_size / 2 - position),
                    amplitude=self.amplitude,
                )
            ]

        dimensions = len(sim_size)
        x, y, z = 0, 0, 0
        if dimensions == 3:
            x, y, z = -sim_size / 2
        elif dimensions == 2:
            x, y = -sim_size / 2
        elif dimensions == 1:
            x = -sim_size / 2
        else:
            raise ValueError("Invalid dimensionality. Problem should be 1, 2, or 3 dimensional")

        assert self.source_plane is not None, "source_plane must be specified for sources other than 'point_source'"
        center = mp.Vector3(
            x=0 if "x" in self.source_plane else x,
            y=0 if "y" in self.source_plane else y,
            z=0 if "z" in self.source_plane else z,
        )

        if self.source_plane == "x":
            size = mp.Vector3(x=shape if isinstance(shape, (int, float)) or shape.shape == () else shape[0])
        elif self.source_plane == "y":
            size = mp.Vector3(y=shape if isinstance(shape, (int, float)) or shape.shape == () else shape[0])
        elif self.source_plane == "z":
            size = mp.Vector3(z=shape if isinstance(shape, (int, float)) or shape.shape == () else shape[0])
        elif self.source_plane == "xy":
            size = mp.Vector3(x=shape[0], y=shape[1])
        elif self.source_plane == "yz":
            size = mp.Vector3(y=shape[0], z=shape[1])
        elif self.source_plane == "xz":
            size = mp.Vector3(x=shape[0], z=shape[1])

        if p == 0:
            self.component = mp.Ex
        elif p == 1:
            self.component = mp.Ey
        elif p == 2:
            self.component = mp.Ez
        else:
            self.vectorial = False
            if dimensions == 1:
                self.component = mp.Ex
            elif dimensions == 2:
                self.component = mp.Ez
            else:
                raise ValueError("Invalid polarization axis")

        if self.type == "plane_wave":
            source_values, _ = plane_wave(
                shape=self.shape,
                origin=self.origin,
                position=position,
                source_plane=self.source_plane,
                pixel_size=pixel_size,
                amplitude=self.amplitude,
                theta=self.theta,
                phi=self.phi,
                wavelength=wavelength,
            )
            if self.vectorial:
                source_values = source_values[0, ...]
        elif self.type == "custom":
            assert (
                self.source_values is not None
            ), "For a custom source, input a source array to the source_values argument"
            source_values = self.source_values.copy()

            for _ in range(3 - source_values.ndim):
                source_values = np.expand_dims(source_values, axis=-1)

        if not self.vectorial and dimensions == 2:
            component = mp.Ez
        else:
            component = self.component

        return [
            mp.Source(
                mp.ContinuousSource(frequency=1 / wavelength),
                component=component,
                center=center,
                size=size,
                amp_data=source_values.astype(np.complex128),
            )
        ]
