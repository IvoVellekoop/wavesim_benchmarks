import numpy as np
from typing import Sequence
from dataclasses import dataclass
from wavesim.engine import SparseArray
from wavesim.engine.index_utils import shape_like
from wavesim.utilities.create_source import point_source, plane_wave, gaussian_beam, polarization_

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

    def set_source(self, pixel_size, permittivity, factory, roi):
        # Check if problem is scalar or vector (3 or 4 elements in source position tuple, respectively)
        self.vectorial = polarization_(self.position)
        self.roi = roi

        if self.type == 'point_source':
            source_values, source_position = point_source(
                position=self.position,
                pixel_size=pixel_size,
                amplitude=self.amplitude,
            )
        elif self.type == 'plane_wave':
            source_values, source_position = plane_wave(
                shape=shape,
                origin=self.origin,
                position=self.position,
                source_plane=self.source_plane, 
                pixel_size=pixel_size,
                amplitude=self.amplitude,
                theta=self.theta,
                phi=self.phi,
                wavelength=self.wavelength,
            )
        elif self.type == 'gaussian_beam':
            source_values, source_position = gaussian_beam(
                shape=shape,
                origin=self.origin,
                position=self.position,
                source_plane=self.source_plane, 
                pixel_size=pixel_size,
                amplitude=self.amplitude,
                theta=self.theta,
                phi=self.phi,
                wavelength=self.wavelength,
                alpha=self.alpha,
                sigma=self.sigma,
            )
        elif self.type == 'custom':
            assert source_values is not None, 'For a custom source, input a source array of shape same as the permittivity to the source_values argument'

            assert source_values.shape == permittivity.shape

            source_position = [0, 0, 0]
        else:
            raise ValueError(f"Source type should be in ['point_source', 'plane_wave', 'gaussian_beam', 'custom']. Invalid type: {self.type}")

        # Create a SparseArray for the sources
        top_left = [s.start for s in self.roi]
        shape = permittivity.shape
        for _ in range(3 - len(shape)):
            shape += (1,)

        if self.vectorial:
            # Add polarization dimension to the following variables 
            self.roi = (slice(None),) + self.roi
            top_left = [0] + top_left
            shape = (3,) + shape
        data = [factory(source_values, dtype=permittivity.dtype)]
        positions = [np.asarray(source_position) + np.asarray(top_left)]
        return SparseArray(data, at=positions, shape=shape)  # self.sources =
