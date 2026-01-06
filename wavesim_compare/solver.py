import wavesim
import macromax
import meep as mp
import numpy as np
from time import time
from abc import ABCMeta, abstractmethod
from typing import Callable, Optional
from wavesim.engine.index_utils import shape_like
from wavesim.engine import CupyArray, NumpyArray
from .source import Source
from .utilities import um

mp.verbosity(0)

class Solver(metaclass=ABCMeta):
    """Base class for all solvers

    This base class defines the interface for variables/parameters and
    operations that are common for all solvers (WaveSim, MacroMax, 
    Meep and any others that are added in the future).

    Solver provides an interface to use, without knowing anything 
    about the particular solver.
    """

    def __init__(
            self, 
            *,
            sim_size: shape_like,
            wavelength: float,
            pixel_size: float,
            boundary_width: float,
            medium: str | np.ndarray,
            refractive_index_medium1: complex,
            refractive_index_medium2: complex | None,
            permittivity: np.ndarray | None = None
        ):
        self.medium = medium
        self.sim_size = sim_size
        self.wavelength = wavelength
        self.pixel_size = float(pixel_size)
        self.boundary_width = boundary_width
        self.refractive_index_medium1 = refractive_index_medium1
        self.refractive_index_medium2 = refractive_index_medium2
        self.permittivity = permittivity

        self.roi = None

        if pixel_size >= wavelength / 2:
            raise ValueError("Pixel size must be < wavelength/2")

        self.n_size = np.array(sim_size) / pixel_size
        if isinstance(sim_size, int) or isinstance(sim_size, float):
            self.n_size = (int(self.n_size),)
        else:
            self.n_size = self.n_size.astype(int)

        self.boundary_width_voxels = (np.asarray(self.boundary_width) / self.pixel_size).astype(int)  # Boundary width in voxels

    def set_permittivity(self):
        if isinstance(self.medium, str):
            if self.medium == 'homogeneous':
                self.permittivity = np.full(
                    shape=self.n_size, 
                    fill_value=self.refractive_index_medium1, 
                    dtype=np.complex64
                )
            elif self.medium == 'custom':
                assert self.permittivity is not None, 'For a custom permittivity, input a permittivity array'

    def pad_permittivity(self):
        # permittivity shape adjusted to include the absorbing boundaries
        self.permittivity = np.pad(self.permittivity, self.boundary_width_voxels, mode='edge')

    def get_roi(self):
        self.roi = tuple(slice(self.boundary_width_voxels, -self.boundary_width_voxels) for _ in range(self.permittivity.ndim))
        for _ in range(3 - self.permittivity.ndim):
            self.roi += (slice(0, None),)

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
        sim_size: shape_like,
        wavelength: float,
        pixel_size: float,
        boundary_width: float = 1.,
        medium: str = 'custom',
        refractive_index_medium1: complex = 1. + 0j,
        refractive_index_medium2: complex | None = None,
        permittivity: np.ndarray | None = None,
        periodic: tuple[bool, bool, bool] | None = None,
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
            wavelength=wavelength,
            pixel_size=pixel_size,
            boundary_width=boundary_width,
            refractive_index_medium1=refractive_index_medium1,
            refractive_index_medium2=refractive_index_medium2,
            permittivity=permittivity,
        )

        self.periodic = periodic
        self.factory = CupyArray if use_gpu else NumpyArray  # resolve to NumpyArray for CPU, CupyArray for GPU acceleration

        if isinstance(self.n_size, int) or isinstance(self.n_size, float):
            self.n_size = (self.n_size, 1, 1)
        elif isinstance(self.n_size, tuple):
            for _ in range(3 - len(self.n_size)):
                self.n_size = tuple(self.n_size) + (1,)

        super().set_permittivity()
        for _ in range(3 - self.permittivity.ndim):
            self.permittivity = np.expand_dims(self.permittivity, axis=-1)
        self.pad_permittivity()
    
    def pad_permittivity(self):
        self.permittivity, self.roi = wavesim.utilities.add_absorbing_boundaries(
            self.factory(self.permittivity),
            self.boundary_width_voxels,
            strength=1.0,
            periodic=self.periodic
        )

    def simulate(
        self,
        source: Source,
        max_iterations: int = 100000,
        threshold: float = 1.0e-6,
        alpha: float = 0.75,
        crop_boundaries: bool = True,
        callback: Optional[Callable] | None = None,
    ) -> tuple[np.ndarray, int, float]:
        sources = source.generate_source(self.wavelength, self.pixel_size, self.permittivity.shape, self.factory, self.roi)

        if source.vectorial:
            domain_ = wavesim.maxwelldomain.Maxwell
            # Add polarization dimension to roi 
            self.roi = (slice(None),) + self.roi
        else:
            domain_ = wavesim.helmholtzdomain.Helmholtz

        domain = domain_(
            permittivity=self.permittivity,
            pixel_size=self.pixel_size,
            wavelength=self.wavelength,
            periodic=self.periodic
        )

        start = time()
        u, iterations, _ = wavesim.iteration.preconditioned_richardson(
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
            u = u[*self.roi].squeeze()

        # Only output the same polarization component as the source
        if source.vectorial:
            u = u[source.position[0], ...]

        return u, iterations, sim_time


class MacroMaxSolver(Solver):
    """MacroMax solver class"""

    def __init__(
        self,
        *,
        sim_size: shape_like,
        wavelength: float,
        pixel_size: float,
        boundary_width: float = 1.,
        medium: str = 'custom',
        refractive_index_medium1: complex = 1. + 0j,
        refractive_index_medium2: complex | None = None,
        permittivity: np.ndarray | None = None,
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
            wavelength=wavelength * um,
            pixel_size=pixel_size * um,
            boundary_width=boundary_width * um,
            refractive_index_medium1=refractive_index_medium1,
            refractive_index_medium2=refractive_index_medium2,
            permittivity=permittivity,
        )

        self.factory = CupyArray if use_gpu else NumpyArray  # resolve to NumpyArray for CPU, CupyArray for GPU acceleration
        super().set_permittivity()
        self.pad_permittivity()
        super().get_roi()

        # Grid
        self.grid_shape = self.permittivity.shape
        self.grid = macromax.Grid(shape=self.grid_shape, step=self.pixel_size)

        # absorbing boundary
        self.bound = macromax.bound.LinearBound(self.grid, thickness=self.boundary_width)

    def simulate(
        self,
        source: Source,
        max_iterations: int = 100000,
        threshold: float = 1.0e-6,
        crop_boundaries: bool = True,
        **kwargs,
    ):
        sources = source.generate_source_macromax(
            self.wavelength, self.pixel_size, self.permittivity.shape, self.factory, self.roi
        )
        # if source.vectorial:
        #     self.roi = (slice(None),) + self.roi

        start = time()
        solution = macromax.solve(
            grid=self.grid,
            vectorial=source.vectorial,
            vacuum_wavelength=self.wavelength,
            source_distribution=sources,
            epsilon=self.permittivity,
            bound=self.bound,
            dtype=np.complex64,
            callback=lambda s: s.residue > threshold and s.iteration < max_iterations
        )
        sim_time = time() - start
        u = solution.E.squeeze()

        # Only output the same polarization component as the source
        if source.vectorial:
            u = u[source.position[0], ...]

        # crop the field
        if crop_boundaries:
            ndim = self.permittivity.ndim #+ source.vectorial  # permittivity dims + if vectorial, polarization dim
            u = u[*self.roi[:ndim]]

        u = u * 1e12  # Scale to Volt·micrometer^{-1} (V·μm^{-1})

        iterations = solution.iteration
        # residual_norm = solution.residue

        return u, iterations, sim_time


class MeepSolver(Solver):
    """Meep solver class"""

    def __init__(
        self,
        *,
        sim_size: shape_like,
        wavelength: float,
        pixel_size: float,
        boundary_width: float = 1.,
        medium: str = 'custom',
        refractive_index_medium1: complex = 1. + 0j,
        refractive_index_medium2: complex | None = None,
        permittivity: np.ndarray | None = None,
        **kwargs,
    ):
        self.geometry = None

        self.name = 'Meep'
        print(f'Running {self.name}...')
        for key, value in kwargs.items():
            setattr(self, key, value)
        super().__init__(
            medium=medium,
            sim_size=sim_size,
            wavelength=wavelength,
            pixel_size=pixel_size,
            boundary_width=boundary_width,
            refractive_index_medium1=refractive_index_medium1,
            refractive_index_medium2=refractive_index_medium2,
            permittivity=permittivity,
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
            self.cell_size = mp.Vector3(*(s + 2 * boundary_width for s in self.sim_size))
            self.cell_size_nonpml = mp.Vector3(*self.sim_size)
            self.dimensions = 3
        else:
            raise ValueError(f"Invalid simulation size {self.sim_size}; should be 1, 2, or 3-dimensional")

        self.nonpml_vol = mp.Volume(
            center=mp.Vector3(),
            size=self.cell_size_nonpml
        )

        self.boundary_layers = [mp.PML(boundary_width)]

        super().set_permittivity()
        self.set_permittivity()
        super().pad_permittivity()
        super().get_roi()

    def set_permittivity(self):
        if isinstance(self.medium, str):
            if self.medium == 'homogeneous':
                self.geometry = []
            elif self.medium == 'custom':
                assert self.refractive_index_medium1 is not None, 'For a custom permittivity, input a background refractive index (refractive_index_medium1)'
                assert self.refractive_index_medium2 is not None, 'For a custom permittivity, input a refractive index for the foreground/material/structure (refractive_index_medium2)'

                medium1 = self.refractive_index_medium1 ** 2  # convert refractive index to permittivity
                medium2 = self.refractive_index_medium2 ** 2  # convert refractive index to permittivity
                permittivity = self.permittivity.copy()
                if permittivity.dtype != bool or (permittivity.min()!=0 and permittivity.max()!=0):
                    permittivity[np.where(permittivity==medium1)] = 0
                    permittivity[np.where(permittivity==medium2)] = 1
                permittivity = permittivity.real

                self.geometry = [
                    mp.Block(
                        size=permittivity.shape,
                        material=mp.MaterialGrid(
                            grid_size=tuple(self.n_size),
                            medium1=mp.Medium(
                                epsilon=medium1.real**2,
                                D_conductivity=2 * np.pi * (1 / self.wavelength) * medium1.imag / medium1.real, # To set complex permittivity https://meep.readthedocs.io/en/master/Materials/#conductivity-and-complex
                            ),
                            medium2=mp.Medium(
                                epsilon=medium2.real**2,
                                D_conductivity=2 * np.pi * (1 / self.wavelength) * medium2.imag / medium2.real,
                            ),
                            weights=permittivity
                        ),
                    )
                ]

    def simulate(
        self,
        source: Source,
        threshold: float = 1.0e-6,
        **kwargs,
    ):
        sources = source.generate_source_meep(self.wavelength, self.pixel_size, np.asarray(self.n_size))
        sim = mp.Simulation(
            cell_size=self.cell_size,
            resolution=self.resolution,
            geometry=self.geometry,
            sources=sources,
            dimensions=self.dimensions,
            boundary_layers=self.boundary_layers,
            force_complex_fields=True,
        )

        # Take the Fourier transform of Ex using add_dft_fields
        dft_obj = sim.add_dft_fields([source.component], 1 / self.wavelength, 0, 1, where=self.nonpml_vol)

        start = time()
        sim.run(until=30)
        # sim.run(until=mp.stop_when_dft_decayed(tol=threshold))
        # sim.run(until_after_sources=100)  # Default 100 in example https://meep.readthedocs.io/en/stable/Python_Tutorials/Frequency_Domain_Solver/

        # sim.init_sim()
        # sim.solve_cw(tol=threshold, maxiters=max_iterations)
        sim_time = time() - start

        # Get the electric field data
        # time-domain solver and then dft to get frequency-domain field
        u = sim.get_dft_array(dft_obj, source.component, 0)
        # The numerical solution needs the following tweaks to somewhat match the analytic solution
        roi = tuple(slice(1, -1) for _ in range(self.dimensions))
        u = u[*roi]
        # The factor below gives the best match with the analytical solution
        # u *= (-1j * 1e-2 * 0.78)
        # convert to resolution dependent factor
        u *= (-1j * 1e-1 * 1.56 / (self.resolution ** self.dimensions))

        iterations = sim.timestep()

        return u, iterations, sim_time
