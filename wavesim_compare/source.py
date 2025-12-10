import meep as mp
import numpy as np
from typing import Sequence
from dataclasses import dataclass
from wavesim.engine import SparseArray
from wavesim.engine.index_utils import shape_like
from wavesim.utilities.create_source import (
    point_source, 
    plane_wave, 
    gaussian_beam, 
    check_source_parameters, 
    polarization_
)
from .utilities import um

mp.verbosity(0)

@dataclass
class Source:
    """Source class to hold source inputs and setup source based on 
    each solver from WaveSim, MacroMax and Meep"""

    type: str
    position: Sequence[float]
    amplitude: complex = 1.0
    source_values: np.ndarray = None
    shape: shape_like = None
    origin: str = None
    source_plane: str = None
    theta: float = None
    phi: float = None
    alpha: float = None
    sigma: float = None

    def __post_init__(self):
        self.vectorial = polarization_(self.position)

    def generate_source(self, wavelength, pixel_size, n_size, factory, roi, position=None, shape=None):
        # Check if problem is scalar or vector (3 or 4 elements in source position tuple, respectively)
        position = self.position if position is None else position
        shape = self.shape if shape is None else shape

        if self.type == 'point_source':
            source_values, source_position = point_source(
                position=position,
                pixel_size=pixel_size,
                amplitude=self.amplitude,
            )
        elif self.type == 'plane_wave':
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
        elif self.type == 'gaussian_beam':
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
        elif self.type == 'custom':
            assert source_values is not None, 'For a custom source, input a source array of shape same as the permittivity to the source_values argument'

            assert source_values.shape == n_size

            source_position = [0, 0, 0]
        else:
            raise ValueError(f"Source type should be in ['point_source', 'plane_wave', 'gaussian_beam', 'custom']. Invalid type: {self.type}")

        # Create a SparseArray for the sources
        top_left = [s.start for s in roi]
        shape = n_size
        for _ in range(3 - len(shape)):
            shape += (1,)

        if self.vectorial:
            # Add polarization dimension to the following variables
            top_left = [0] + top_left
            shape = (3,) + shape
        data = [factory(source_values, dtype=np.complex64)]
        positions = [np.asarray(source_position) + np.asarray(top_left)]
        return SparseArray(data, at=positions, shape=shape)

    def generate_source_macromax(self, wavelength, pixel_size, n_size, factory, roi):
        position = np.asarray(self.position)
        position[self.vectorial:] = position[self.vectorial:] * um
        shape = np.array(self.shape) * um if self.shape is not None else self.shape
        return self.generate_source(wavelength, pixel_size, n_size, factory, roi, position, shape).gather().squeeze()

    def generate_source_meep(self, wavelength, pixel_size, n_size, boundary_width):#, factory, roi): #, sim_size, boundary_width):#
        if self.source_plane is not None:
            self.source_plane = ''.join(sorted(self.source_plane.lower()))

        sim_size = n_size * pixel_size

        # top_left = [s.start for s in roi]
        # shape = n_size
        # for _ in range(3 - len(shape)):
        #     shape += (1,)

        # if self.vectorial:
        #     # Add polarization dimension to the following variables
        #     top_left = [0] + top_left
        #     shape = (3,) + shape

        p = self.position[0] if self.vectorial else None
        position = np.asarray(self.position)

        check_source_parameters(position=position, shape=self.shape, source_plane=self.source_plane)

        if self.type == 'point_source':
            sources = [
                mp.Source(
                    mp.GaussianSource(frequency=1 / wavelength, width=1),  # frequency in  micrometer^{-1} (μm^{-1})
                    component=mp.Ex,  # electric field component
                    center=mp.Vector3(sim_size/2 - position),
                    amplitude=self.amplitude
                )
            ]
        elif self.type == 'plane_wave':
            source_size = position
            source_size[self.vectorial:] = position[self.vectorial:] + 2 * boundary_width
            if self.source_plane == 'x':
                size = mp.Vector3(x=source_size), 
            elif self.source_plane == 'y':
                size = mp.Vector3(y=source_size), 
            elif self.source_plane == 'z':
                size = mp.Vector3(z=source_size), 
            elif self.source_plane == 'xy':
                size = mp.Vector3(x=source_size, y=source_size), 
            elif self.source_plane == 'yz':
                size = mp.Vector3(y=source_size, z=source_size), 
            elif self.source_plane == 'xz':
                size = mp.Vector3(x=source_size, z=source_size), 
            
            if p==0:
                component = mp.Ex
            elif p==1:
                component = mp.Ey
            elif p==2:
                component = mp.Ez
            else:
                raise ValueError("Invalid polarization axis")

            sources = [
                mp.Source(
                    # mp.ContinuousSource(frequency=1 / wavelength, is_integrated=True), 
                    mp.GaussianSource(frequency=1 / wavelength, is_integrated=True), 
                    component=component,
                    center=mp.Vector3(-sim_size[1]/2),
                    size=size,
                    amplitude=self.amplitude
                )
            ]

        # # use this generic source generation instead
        # self.sources = [
        #     mp.Source(
        #         mp.ContinuousSource(frequency=1 / self.wavelength),
        #         component=component,
        #         amp_data=source.generate_source()
        #     )
        # ]

        return sources
