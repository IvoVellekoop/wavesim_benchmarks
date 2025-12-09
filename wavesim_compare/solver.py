import wavesim
import macromax
import meep as mp
import numpy as np
from time import time
from abc import ABCMeta, abstractmethod
from typing import Callable, Optional, Sequence
from wavesim.engine.index_utils import shape_like
from wavesim.engine import CupyArray, NumpyArray, SparseArray
from .source import Source

um = 1.e-6
mp.verbosity(0)

class Solver(metaclass=ABCMeta):
    """Base class for all solvers

    This base class defines the interface for variables/parmeters and 
    operations that are common for all solvers (WaveSim, MacroMax, 
    Meep and any others that are added in the future).

    Solver provides an interface to use, without knowing anything 
    about the particular solver.
    """

    def __init__(
            self, 
            *,
            medium: str | np.ndarray,
            sim_size: shape_like,
            refractive_index: complex,
            wavelength: float,
            pixel_size: float,
            boundary_width: float,
        ):
        self.medium = medium
        self.sim_size = sim_size
        self.refractive_index = refractive_index
        self.wavelength = wavelength
        self.pixel_size = float(pixel_size)
        self.boundary_width = boundary_width

        if pixel_size >= wavelength / 2:
            raise ValueError("Pixel size must be < wavelength/2")

        self.n_size = np.array(sim_size) / pixel_size
        if isinstance(sim_size, int) or isinstance(sim_size, float):
            self.n_size = int(self.n_size)
        else:
            self.n_size = self.n_size.astype(int)

    def set_permittivity(self):
        if isinstance(self.medium, str):
            if self.medium == 'free_space':
                self.permittivity = np.full(
                    shape=self.n_size, 
                    fill_value=self.refractive_index, 
                    dtype=np.complex64
                )

    @abstractmethod
    def pad_permittivity(self):
        ...

    # def source(
    #         self, 
    #         type: str,
    #         position: Sequence[float],
    #         amplitude: complex = 1.0,
    #         source_values: np.ndarray = None,
    #         shape: shape_like = None,
    #         origin: str = None,
    #         source_plane: str = None,
    #         theta: float = None,
    #         phi: float = None,
    #         alpha: float = None,
    #         sigma: float = None
    #     ):

    #     # Check if problem is scalar or vector (3 or 4 elements in source position tuple, respectively)
    #     self.vectorial = wavesim.utilities.create_source.polarization_(position)

    #     if type == 'point_source':
    #         source_values, source_position = wavesim.utilities.create_source.point_source(
    #             position=position,
    #             pixel_size=self.pixel_size,
    #             amplitude=amplitude
    #         )
    #     elif type == 'plane_wave':
    #         source_values, source_position = wavesim.utilities.create_source.plane_wave(
    #             shape=shape,
    #             origin=origin,
    #             position=position,
    #             source_plane=source_plane, 
    #             pixel_size=self.pixel_size,
    #             amplitude=amplitude,
    #             theta=theta,
    #             phi=phi,
    #             wavelength=self.wavelength,
    #         )
    #     elif type == 'gaussian_beam':
    #         source_values, source_position = wavesim.utilities.create_source.gaussian_beam(
    #             shape=shape,
    #             origin=origin,
    #             position=position,
    #             source_plane=source_plane, 
    #             pixel_size=self.pixel_size,
    #             amplitude=amplitude,
    #             theta=theta,
    #             phi=phi,
    #             wavelength=self.wavelength,
    #             alpha=alpha,
    #             sigma=sigma,
    #         )
    #     elif type == 'custom':
    #         assert source_values is not None, 'For a custom source, input a source array of shape same as the permittivity to the source_values argument'

    #         assert source_values.shape == self.n_size

    #         source_position = [0, 0, 0]
    #     else:
    #         raise ValueError(f"Source type should be in ['point_source', 'plane_wave', 'gaussian_beam', 'custom']. Invalid type: {type}")

    #     # Create a SparseArray for the sources
    #     top_left = [s.start for s in self.roi]
    #     shape = self.permittivity.shape
    #     for _ in range(3 - len(shape)):
    #         shape += (1,)

    #     if self.vectorial:
    #         # Add polarization dimension to the following variables 
    #         self.roi = (slice(None),) + self.roi
    #         top_left = [0] + top_left
    #         shape = (3,) + shape
    #     data = [self.factory(source_values, dtype=self.permittivity.dtype)]
    #     positions = [np.asarray(source_position) + np.asarray(top_left)]
    #     self.sources = SparseArray(data, at=positions, shape=shape)

    @abstractmethod
    def simulate(
        self,
        source: Source,
        max_iterations: int,
        threshold: float,
        alpha: float,
        crop_boundaries: bool,
        callback: Optional[Callable],
    ):
        ...


class WaveSimSolver(Solver):
    """WaveSim solver class"""

    def __init__(
        self, 
        *, 
        medium,
        sim_size,
        wavelength,
        pixel_size,
        refractive_index: complex = 1. + 0j,
        boundary_width: float = 1.,
        periodic: tuple[bool, bool, bool] = None,
        use_gpu: bool = True,
        **kwargs,
    ):
        self.name = 'WaveSim'
        print(f'Running {self.name}...')
        for key, value in kwargs.items():
            setattr(self, key, value)
        super().__init__(
            medium=medium,
            sim_size=sim_size,
            refractive_index=refractive_index,
            wavelength=wavelength,
            pixel_size=pixel_size,
            boundary_width=boundary_width,
        )

        self.periodic = periodic
        self.factory = CupyArray if use_gpu else NumpyArray  # resolve to NumpyArray for CPU, CupyArray for GPU acceleration

        if isinstance(self.n_size, int) or isinstance(self.n_size, float):
            self.n_size = (self.n_size, 1, 1)
        elif len(self.n_size) == 2:
            self.n_size = tuple(self.n_size) + (1,)

        super().set_permittivity()
        self.pad_permittivity()
    
    def pad_permittivity(self):
        # permittivity shape adjusted to include the absorbing boundaries
        self.boundary_width_voxels = (np.asarray(self.boundary_width) / self.pixel_size).astype(int)  # Boundary width in voxels
        self.permittivity, self.roi = wavesim.utilities.add_absorbing_boundaries(
            self.factory(self.permittivity), 
            self.boundary_width_voxels, 
            strength=1.0, 
            periodic=self.periodic)

    # def source(self, type, position, amplitude = 1, source_values = None, shape = None, origin = None, source_plane = None, theta = None, phi = None, alpha = None, sigma = None):
    #     return super().source(type, position, amplitude, source_values, shape, origin, source_plane, theta, phi, alpha, sigma)

    def simulate(
        self, 
        source: Source,
        max_iterations: int = 100000,
        threshold: float = 1.0e-6,
        alpha: float = 0.75,
        crop_boundaries: bool = True,
        callback: Optional[Callable] = None,
    ):
        sources = source.set_source(self.pixel_size, self.permittivity, self.factory, self.roi)

        if source.vectorial:
            domain = wavesim.maxwelldomain.Maxwell
        else:
            domain = wavesim.helmholtzdomain.Helmholtz
        domain = domain(
            permittivity=self.permittivity, 
            pixel_size=self.pixel_size, 
            wavelength=self.wavelength, 
            periodic=self.periodic
        )

        start = time()
        u, iterations, residual_norm = wavesim.iteration.preconditioned_richardson(
            domain,
            sources,
            alpha=alpha,
            max_iterations=max_iterations,
            threshold=threshold,
            callback=callback,
        )
        sim_time = time() - start
        # crop the field
        if crop_boundaries:
            u = u[*source.roi].squeeze()
        return u, iterations, sim_time


class MacroMaxSolver(Solver):
    """MacroMax solver class"""

    def __init__(
        self, 
        *, 
        medium,
        sim_size,
        wavelength,
        pixel_size,
        refractive_index: complex = 1. + 0j,
        boundary_width: float = 1.,
        use_gpu: bool = True,
        **kwargs,
    ):
        self.name = 'MacroMax'
        print(f'Running {self.name}...')
        for key, value in kwargs.items():
            setattr(self, key, value)
        super().__init__(
            medium=medium,
            sim_size=np.array(sim_size) * um,
            refractive_index=refractive_index,
            wavelength=wavelength * um,
            pixel_size=pixel_size * um,
            boundary_width=boundary_width * um,
        )

        self.factory = CupyArray if use_gpu else NumpyArray  # resolve to NumpyArray for CPU, CupyArray for GPU acceleration
        super().set_permittivity()
        self.pad_permittivity()

        # Grid
        self.grid_shape = self.permittivity.shape
        self.grid = macromax.Grid(shape=self.grid_shape, step=self.pixel_size)

        # absorbing boundary
        self.bound = macromax.bound.LinearBound(self.grid, thickness=self.boundary_width)

    def pad_permittivity(self):
        # permittivity shape adjusted to include the absorbing boundaries
        self.boundary_width_voxels = (np.asarray(self.boundary_width) / self.pixel_size).astype(int)  # Boundary width in voxels
        self.permittivity = np.pad(self.permittivity, self.boundary_width_voxels, mode='edge')
        self.roi = tuple(slice(self.boundary_width_voxels, -self.boundary_width_voxels) for _ in range(self.permittivity.ndim))
        for _ in range(3 - self.permittivity.ndim):
            self.roi += (slice(0, None),)

    def source(
        self, 
        type, 
        position, 
        amplitude = 1, 
        source_values = None, 
        shape = None, 
        origin = None, 
        source_plane = None, 
        theta = None, 
        phi = None, 
        alpha = None, 
        sigma = None
    ):
        self.vectorial = wavesim.utilities.create_source.polarization_(position)
        position = np.asarray(position)
        position[self.vectorial:] = position[self.vectorial:] * um

        shape = np.array(shape) * um if shape is not None else shape

        return super().source(
            type, 
            position, 
            amplitude, 
            source_values, 
            shape, 
            origin, 
            source_plane, 
            theta, 
            phi, 
            alpha, 
            sigma
        )

    def simulate(
        self,
        source: Source,
        max_iterations: int = 100000,
        threshold: float = 1.0e-6,
        crop_boundaries: bool = True,
    ):
        start = time()
        solution = macromax.solve(
            grid=self.grid, 
            vectorial=self.vectorial,
            vacuum_wavelength=self.wavelength, 
            source_distribution=self.sources.gather().squeeze(), 
            epsilon=self.permittivity, 
            bound=self.bound, 
            dtype=np.complex64, 
            callback=lambda s: s.residue > threshold and s.iteration < max_iterations)
        sim_time = time() - start
        # crop the field
        if crop_boundaries:
            ndim = self.permittivity.ndim + self.vectorial  # permittivity dims + if vectorial, polarization dim
            u = solution.E.squeeze()[*self.roi[:ndim]]
        u = u * 1e12  # Scale to Volt·micrometer^{-1} (V·μm^{-1})
        iterations = solution.iteration
        residual_norm = solution.residue

        return u, iterations, sim_time


class MeepSolver(Solver):
    """Meep solver class"""

    def __init__(
        self, 
        *, 
        medium,
        sim_size,
        wavelength,
        pixel_size,
        refractive_index: complex = 1. + 0j,
        boundary_width: float = 1.,
        **kwargs,
    ):
        self.name = 'Meep'
        print(f'Running {self.name}...')
        for key, value in kwargs.items():
            setattr(self, key, value)
        super().__init__(
            medium=medium,
            sim_size=sim_size,
            refractive_index=refractive_index,
            wavelength=wavelength,
            pixel_size=pixel_size,
            boundary_width=boundary_width,
        )

        self.resolution = self.wavelength / self.pixel_size

        if isinstance(self.sim_size, int) or isinstance(self.sim_size, float):
            self.cell_size = mp.Vector3(0, 0, self.sim_size + 2 * boundary_width)
            self.cell_size_nonpml = mp.Vector3(0, 0, self.sim_size)
            self.dimensions = 1
        elif len(self.sim_size) == 2:
            self.cell_size = mp.Vector3(*(s + 2 * boundary_width for s in self.sim_size), 0)
            self.cell_size_nonpml = mp.Vector3(*self.sim_size, 0)
            self.dimensions = 2
        elif len(self.sim_size) == 3:
            self.cell_size = mp.Vector3((s + 2 * boundary_width for s in self.sim_size))
            self.cell_size_nonpml = mp.Vector3(*self.sim_size)
            self.dimensions = 3
        else:
            raise ValueError(f"Invalid simulation size {self.sim_size}; should be 1, 2, or 3-dimensional")

        self.nonpml_vol = mp.Volume(
            center=mp.Vector3(),
            size=self.cell_size_nonpml
        )

        self.boundary_layers = [mp.PML(boundary_width)]

        self.set_permittivity()

    def set_permittivity(self):
        if isinstance(self.medium, str):
            if self.medium == 'free_space':
                self.geometry = []

    def pad_permittivity(self):
        ...

    def source(
        self, 
        type, 
        position, 
        amplitude = 1, 
        source_values = None, 
        shape = None, 
        origin = None, 
        source_plane = None, 
        theta = None, 
        phi = None, 
        alpha = None, 
        sigma = None
    ):
        if source_plane is not None:
            source_plane = ''.join(sorted(source_plane.lower()))

        self.vectorial = wavesim.utilities.create_source.polarization_(position)
        p = position[0] if self.vectorial else None
        self.position = np.asarray(position)

        wavesim.utilities.create_source.check_source_parameters(position=self.position, shape=shape, source_plane=source_plane)
        
        if type == 'point_source':
            self.sources = [
                mp.Source(
                    mp.GaussianSource(frequency=1 / self.wavelength, width=1),  # frequency in  micrometer^{-1} (μm^{-1})
                    component=mp.Ex,  # electric field component
                    center=mp.Vector3(self.sim_size/2 - self.position),
                    amplitude=amplitude
                )
            ]
        elif type == 'plane_wave':
            source_size = self.position
            source_size[self.vectorial:] = self.position[self.vectorial:] + 2 * self.boundary_width
            if source_plane == 'x':
                size = mp.Vector3(x=source_size), 
            elif source_plane == 'y':
                size = mp.Vector3(y=source_size), 
            elif source_plane == 'z':
                size = mp.Vector3(z=source_size), 
            elif source_plane == 'xy':
                size = mp.Vector3(x=source_size, y=source_size), 
            elif source_plane == 'yz':
                size = mp.Vector3(y=source_size, z=source_size), 
            elif source_plane == 'xz':
                size = mp.Vector3(x=source_size, z=source_size), 
            
            if p==0:
                component = mp.Ex
            elif p==1:
                component = mp.Ey
            elif p==2:
                component = mp.Ez
            else:
                raise ValueError("Invalid polarization axis")

            self.sources = [
                mp.Source(
                    mp.ContinuousSource(frequency=1 / self.wavelength, is_integrated=True), 
                    component=component,
                    center=mp.Vector3(-self.sim_size[1]/2),
                    size=size,
                    amplitude=amplitude
                )
            ]

    def simulate(
        self, 
        source: Source,
    ):
        sim = mp.Simulation(
            cell_size=self.cell_size,
            resolution=self.resolution,
            geometry=self.geometry,
            sources=self.sources,
            dimensions=self.dimensions,
            boundary_layers=self.boundary_layers,
            force_complex_fields=True, 
        )
    
        # Take the Fourier transform of Ex using add_dft_fields
        dft_obj = sim.add_dft_fields([mp.Ex], 1 / self.wavelength, 0, 1, where=self.nonpml_vol)

        start = time()
        # sim.run(until=30)
        # sim.run(until=mp.stop_when_dft_decayed(tol=threshold))
        sim.run(until_after_sources=100)  # Default 100 in example https://meep.readthedocs.io/en/stable/Python_Tutorials/Frequency_Domain_Solver/

        # sim.init_sim()
        # sim.solve_cw(tol=threshold, maxiters=max_iterations)
        sim_time = time() - start

        # Get the electric field data
        # time-domain solver and then dft to get frequency-domain field
        u = sim.get_dft_array(dft_obj, mp.Ex, 0)
        # The numerical solution needs the following tweaks to somewhat match the analytic solution
        roi = tuple(slice(1, -1) for _ in range(self.dimensions))
        u = u[*roi]
        # The factor below gives the best match with the analytical solution
        # u *= (-1j * 1e-2 * 0.78)
        # convert to resolution dependent factor
        u *= (-1j * 1e-1 * 1.56 / self.resolution)

        iterations = sim.timestep()

        return u, iterations, sim_time
