import meep as mp

# from kwave.kgrid import kWaveGrid
# from kwave.kmedium import kWaveMedium
# from kwave.ksource import kSource
# from kwave.ksensor import kSensor
# from kwave.kspaceFirstOrder import kspaceFirstOrder
# from kwave import BINARY_PATH
import macromax
import wavesim

# import wavesim_old

import os
import h5py
import cupy as cp
import numpy as np
from io import StringIO
from timeit import default_timer
from subprocess import run, DEVNULL
from typing import Callable, Optional
from abc import ABCMeta, abstractmethod
from wavesim.engine.index_utils import shape_like
from wavesim.engine import CupyBackend, NumpyBackend, Medium
from .source import Source
from .utilities import um, results_dict

try:
    import matlab.engine

    use_engine = "matlab"
except ModuleNotFoundError:
    from oct2py import octave

    use_engine = "octave"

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
        sim_size: shape_like | np.ndarray,
        wavelength: float,
        pixel_size: float,
        boundary_width: float,
        medium: str | np.ndarray,
        refractive_index_medium1: complex,
        refractive_index_medium2: complex | None,
        permittivity: np.ndarray | None = None,
        source: Source,
        pseudo_propagation_distance: float | None = None,
    ):
        self.medium = medium
        self.sim_size = sim_size
        self.wavelength = wavelength
        self.pixel_size = float(pixel_size)
        self.boundary_width = boundary_width
        self.refractive_index_medium1 = refractive_index_medium1
        self.refractive_index_medium2 = refractive_index_medium2
        self.permittivity = permittivity
        self.pseudo_propagation_distance = pseudo_propagation_distance
        self.source = source

        self.roi = None

        if self.pixel_size >= self.wavelength / 2:
            raise ValueError("Pixel size must be < wavelength/2")

        self.n_size = np.round(np.array(sim_size) / pixel_size)
        if isinstance(sim_size, int) or isinstance(sim_size, float):
            self.n_size = (int(self.n_size),)
        else:
            self.n_size = tuple(self.n_size.astype(int))

        self.boundary_width_voxels = (np.round(np.asarray(self.boundary_width) / self.pixel_size)).astype(
            int
        )  # Boundary width in voxels

    def set_permittivity(self):
        if isinstance(self.medium, str):
            if self.medium == "homogeneous":
                self.permittivity = np.full(
                    shape=tuple(self.n_size), fill_value=self.refractive_index_medium1**2, dtype=np.complex64
                )
            elif self.medium == "custom":
                assert self.permittivity is not None, "For a custom permittivity, input a permittivity array"

    def pad_permittivity(self):
        for _ in range(3 - self.permittivity.ndim):
            self.permittivity = np.expand_dims(self.permittivity, axis=-1)

        # # permittivity shape adjusted to include the absorbing boundaries
        medium = Medium(
            permittivity=self.permittivity,
            boundary_widths=self.boundary_width_voxels,
            periodic=self.periodic,
            pixel_size=self.pixel_size,
            backend=self.backend,
        )

        self.permittivity = medium.permittivity
        self.roi = medium.roi_slices

    def get_roi(self):
        self.roi = tuple(
            slice(self.boundary_width_voxels, None if self.boundary_width_voxels == 0 else -self.boundary_width_voxels)
            for _ in range(self.permittivity.ndim)
        )
        for _ in range(3 - self.permittivity.ndim):
            self.roi += (slice(0, None),)

    @abstractmethod
    def setup_simulation(self): ...

    @abstractmethod
    def simulate(
        self,
        max_iterations: int | None,
        threshold: float,
        crop_boundaries: bool,
        alpha: float,
        callback: Optional[Callable],
    ) -> dict[str, np.ndarray | int | float | None]: ...


class MeepSolver(Solver):
    """Meep solver class"""

    def __init__(
        self,
        *,
        sim_size: shape_like,
        wavelength: float,
        pixel_size: float,
        source: Source,
        boundary_width: float | None = None,
        medium: str = "custom",
        refractive_index_medium1: complex = 1.0 + 0j,
        refractive_index_medium2: complex | None = None,
        permittivity: np.ndarray | None = None,
        pseudo_propagation_distance: float | None = None,
        periodic: tuple[bool, bool, bool] | None = None,
        **kwargs,
    ):
        self.geometry: list = [None]

        self.name = "Meep"
        print(f"Setting up {self.name}...")
        for key, value in kwargs.items():
            setattr(self, key, value)
        if boundary_width is None:
            boundary_width = 4 * wavelength  # boundary width in micrometer (μm)
        super().__init__(
            medium=medium,
            sim_size=sim_size,
            wavelength=wavelength,
            pixel_size=pixel_size,
            boundary_width=boundary_width,
            refractive_index_medium1=refractive_index_medium1,
            refractive_index_medium2=refractive_index_medium2,
            permittivity=permittivity,
            pseudo_propagation_distance=pseudo_propagation_distance,
            source=source,
        )

        self.resolution = self.wavelength / self.pixel_size
        self.periodic = periodic
        self.k_point = (
            False  # default k-point for non-periodic simulations; will be updated if periodicity is specified
        )
        pml_size = [
            2 * self.boundary_width
        ] * 3  # default PML size in all dimensions; will be updated to 0 for periodic dimensions
        self.boundary_layers = []  # initialize boundary layers list

        if isinstance(self.sim_size, int) or isinstance(self.sim_size, float):
            self.dimensions = 1
            self.cell_size_nonpml = mp.Vector3(0, 0, self.sim_size)
            if self.periodic[0]:
                self.cell_size = mp.Vector3(0, 0, self.sim_size)
                self.k_point = mp.Vector3(0, 0, 0)  # set k-point for periodicity in x-direction
            else:
                self.cell_size = mp.Vector3(0, 0, self.sim_size + 2 * self.boundary_width)
                self.boundary_layers = [mp.PML(self.boundary_width)]
        elif len(self.sim_size) == 2:
            self.dimensions = 2
            self.cell_size_nonpml = mp.Vector3(*self.sim_size, 0)
            for d in range(self.dimensions):
                if self.periodic[d]:
                    pml_size[d] = 0.0  # set PML size to 0 for periodic dimensions
                    self.k_point = mp.Vector3(0, 0, 0)  # set k-point for periodicity in x and/or y direction
                else:
                    if d == 0:
                        self.boundary_layers.append(
                            mp.PML(self.boundary_width, direction=mp.X)
                        )  # set PML for non-periodic x dimension
                    elif d == 1:
                        self.boundary_layers.append(
                            mp.PML(self.boundary_width, direction=mp.Y)
                        )  # set PML for non-periodic y dimension
            self.cell_size = mp.Vector3(*(s + p for s, p in zip(self.sim_size, pml_size[: self.dimensions])), 0)
        elif len(self.sim_size) == 3:
            self.dimensions = 3
            self.cell_size_nonpml = mp.Vector3(*self.sim_size)
            for d in range(self.dimensions):
                if self.periodic[d]:
                    pml_size[d] = 0.0  # set PML size to 0 for periodic dimensions
                    self.k_point = mp.Vector3(0, 0, 0)  # set k-point for periodicity in x, y, and/or z direction
                else:
                    if d == 0:
                        self.boundary_layers.append(
                            mp.PML(self.boundary_width, direction=mp.X)
                        )  # set PML for non-periodic x dimension
                    elif d == 1:
                        self.boundary_layers.append(
                            mp.PML(self.boundary_width, direction=mp.Y)
                        )  # set PML for non-periodic y dimension
                    elif d == 2:
                        self.boundary_layers.append(
                            mp.PML(self.boundary_width, direction=mp.Z)
                        )  # set PML for non-periodic z dimension
            self.cell_size = mp.Vector3(*(s + p for s, p in zip(self.sim_size, pml_size)))
        else:
            raise ValueError(f"Invalid simulation size {self.sim_size}; should be 1, 2, or 3-dimensional")

        self.nonpml_vol = mp.Volume(center=mp.Vector3(), size=self.cell_size_nonpml)

        self.backend = NumpyBackend(np.float32)

        super().set_permittivity()
        self.set_permittivity()
        super().pad_permittivity()
        self.permittivity = self.permittivity.gather().squeeze()
        self.setup_simulation()

    def set_permittivity(self):
        if isinstance(self.medium, str):
            if self.medium == "homogeneous":
                self.geometry = []
            elif self.medium == "custom":
                assert (
                    self.refractive_index_medium1 is not None
                ), "For a custom permittivity, input a background refractive index (refractive_index_medium1)"
                assert (
                    self.refractive_index_medium2 is not None
                ), "For a custom permittivity, input a refractive index for the foreground/material/structure (refractive_index_medium2)"

                medium1 = self.refractive_index_medium1**2  # convert refractive index to permittivity
                medium2 = self.refractive_index_medium2**2  # convert refractive index to permittivity
                permittivity = self.permittivity.copy()
                if permittivity.dtype != bool or (permittivity.min() != 0 and permittivity.max() != 0):
                    permittivity[np.where(permittivity == medium1)] = 0
                    permittivity[np.where(permittivity == medium2)] = 1
                permittivity = permittivity.real

                self.geometry = [
                    mp.Block(
                        size=self.sim_size,
                        material=mp.MaterialGrid(
                            grid_size=tuple(self.n_size),
                            medium1=mp.Medium(
                                epsilon=medium1.real,
                                D_conductivity=2
                                * np.pi
                                * (1 / self.wavelength)
                                * medium1.imag
                                / medium1.real,  # To set complex permittivity https://meep.readthedocs.io/en/master/Materials/#conductivity-and-complex
                            ),
                            medium2=mp.Medium(
                                epsilon=medium2.real,
                                D_conductivity=2 * np.pi * (1 / self.wavelength) * medium2.imag / medium2.real,
                            ),
                            weights=permittivity,
                            beta=1.0e16,
                        ),
                    )
                ]

    def setup_simulation(self):
        sources = self.source.generate_source_meep(self.wavelength, self.pixel_size, np.asarray(self.n_size))
        self.sim = mp.Simulation(
            cell_size=self.cell_size,
            resolution=self.resolution,
            geometry=self.geometry,
            sources=sources,
            dimensions=self.dimensions,
            boundary_layers=self.boundary_layers,
            force_complex_fields=True,
            k_point=self.k_point,
        )

        # Set the number of time steps to run for based on pseudopropagation distance and estimated pseudo-propagation distance in wavelengths per iteration
        k_m = (np.sqrt(self.permittivity) * 2 * np.pi / self.wavelength).max()  # maximum wavenumber in the simulation
        self.ppd_per_iter = (
            np.abs(np.pi / (4 * k_m * np.sqrt(self.dimensions))) / self.wavelength
        )  # pseudo-propagation distance in wavelengths per iteration

    def simulate(self, max_iterations: int | None = None, **kwargs) -> tuple[np.ndarray, int, float]:
        print(f"Running {self.name}...")
        self.sim.restart_fields()

        # Take the Fourier transform of Ex using add_dft_fields
        dft_obj = self.sim.add_dft_fields([self.source.component], 1 / self.wavelength, 0, 1, where=self.nonpml_vol)

        if max_iterations is None:
            max_iterations = int(np.ceil(self.pseudo_propagation_distance / self.ppd_per_iter))

        start = default_timer()
        self.sim.run(until=max_iterations)
        sim_time = default_timer() - start

        # Get the electric field data
        # time-domain solver and then dft to get frequency-domain field
        u = self.sim.get_dft_array(dft_obj, self.source.component, 0)

        # The numerical solution has extra length of 1 or 2 voxels in each dimension, which needs to be cropped
        roi = [None] * self.dimensions
        for i in range(self.dimensions):
            if (u.shape[i] - self.n_size[i]) == 2:
                roi[i] = slice(1, -1)
            elif (u.shape[i] - self.n_size[i]) == 1:
                roi[i] = slice(0, -1)
            elif (u.shape[i] - self.n_size[i]) == 0:
                roi[i] = slice(None)

        u = u[*roi]
        assert u.shape == self.n_size, f"shape of u {u.shape} != expected output shape {self.n_size}"

        # The factor below gives the best match with the (analytical 1d) solution
        # u *= (-1j * 1e-2 * 0.78)
        # convert to resolution dependent factor
        u *= -1j * 1e-1 * 1.56 / (self.resolution**self.dimensions)

        iterations = self.sim.timestep()

        return results_dict(u, iterations, sim_time)


class kWaveSolver(Solver):
    """k-Wave (MATLAB) solver class"""

    def __init__(
        self,
        *,
        sim_size: shape_like,
        wavelength: float,
        pixel_size: float,
        source: Source,
        boundary_width: float = 0.0,
        medium: str = "custom",
        refractive_index_medium1: complex = 1.0 + 0j,
        refractive_index_medium2: complex | None = None,
        permittivity: np.ndarray | None = None,
        pseudo_propagation_distance: float | None = None,
        periodic: tuple[bool, bool, bool] | None = None,
        use_gpu: bool = True,
        c_ref: float = 299792458,  # reference speed of light in vacuum in m/s
        filename: str | None = "kwave",
        **kwargs,
    ):
        self.name = "kWave"
        print(f"Setting up {self.name}...")
        for key, value in kwargs.items():
            setattr(self, key, value)
        # if boundary_width is None:
        #     boundary_width = 10 * wavelength  # boundary width in micrometer (μm)
        super().__init__(
            medium=medium,
            sim_size=np.array(sim_size) * um,
            wavelength=wavelength * um,
            pixel_size=pixel_size * um,
            boundary_width=boundary_width * um,
            refractive_index_medium1=refractive_index_medium1,
            refractive_index_medium2=refractive_index_medium2,
            permittivity=permittivity,
            pseudo_propagation_distance=pseudo_propagation_distance * um,
            source=source,
        )

        if isinstance(self.sim_size, int) or isinstance(self.sim_size, float):
            self.dimensions = 1
        elif len(self.sim_size) == 2:
            self.dimensions = 2
        elif len(self.sim_size) == 3:
            self.dimensions = 3
        else:
            raise ValueError(f"Invalid simulation size {self.sim_size}; should be 1, 2, or 3-dimensional")

        self.periodic = periodic
        self.use_gpu = use_gpu
        self.backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
        self.input_filename = f"examples/{filename}_input.h5"
        self.output_filename = f"examples/{filename}_output.h5"

        # PML size values in pixels for each dimension; 0 for periodic, k-Wave default for non-periodic (20 for 1D and 2D, 10 for 3D)
        self.PMLSize = np.array(
            [0.0 if p else (20.0 if self.dimensions < 3 else 10.0) for p in self.periodic[: self.dimensions]]
        )

        super().set_permittivity()
        self.c_ref = c_ref  # reference speed of light in vacuum in m/s
        self.light_speed = c_ref / np.real(
            np.sqrt(self.permittivity)
        )  # k-Wave uses sound speed and density, so convert permittivity to effective sound (light) speed
        super().get_roi()
        self.eng = None
        self.setup_simulation()

    def _get_eng(self):
        if self.eng is None:
            if use_engine == "matlab":
                self.eng = matlab.engine.start_matlab()
            elif use_engine == "octave":
                self.eng = octave
            else:
                raise ValueError("Invalid use_engine. Should be 'matlab' or 'octave'")

            self.eng.addpath(self.eng.genpath("examples/"))
        return self.eng

    def setup_simulation(self):
        self.sources = self.source.generate_source_macromax(
            self.wavelength, self.pixel_size, self.light_speed.shape, self.backend, self.roi
        ).astype(np.float32)

        try:
            os.remove(self.input_filename)  # clean up input file
            os.remove(self.output_filename)  # clean up output file
        except OSError:
            pass  # if files are already removed or cannot be removed, ignore the error

        if self.dimensions != 1:
            eng = self._get_eng()
            self.iterations, self.iterations_extra, self.kwave_path = eng.setup_kwave_simulation(
                self.sim_size,
                self.wavelength,
                self.pixel_size,
                self.sources,
                self.light_speed,
                self.pseudo_propagation_distance,
                self.PMLSize,
                self.dimensions,
                self.use_gpu,
                self.input_filename,
                nargout=3,  # can be varied to get the required outputs
                stdout=StringIO(),
                stderr=StringIO(),
            )

    def simulate(
        self, max_iterations: int | None = None, threshold: float = 1.0e-16, crop_boundaries: bool = True, **kwargs
    ) -> tuple[np.ndarray, int, float]:
        print(f"Running {self.name}...")
        eng = self._get_eng()
        if use_engine == "matlab":
            error = matlab.engine.MatlabExecutionError

        # For 1D simulations, k-Wave has no C++ implementation, so we run the MATLAB code directly. For 2D and 3D, we run the C++ binaries.
        if self.dimensions == 1:
            start = default_timer()
            try:
                self.iterations, self.iterations_extra, self.kwave_path, u_time = eng.setup_kwave_simulation(
                    self.sim_size,
                    self.wavelength,
                    self.pixel_size,
                    self.sources[..., None],
                    self.light_speed[..., None],
                    self.pseudo_propagation_distance,
                    self.PMLSize,
                    self.dimensions,
                    self.use_gpu,
                    self.input_filename,
                    nargout=4,  # can be varied to get the required outputs
                    # stdout=StringIO(),
                    # stderr=StringIO(),
                )
            except error:
                raise MemoryError
            sim_time = default_timer() - start
            u_time = np.array(u_time)
            peak_memory = None  # Not straightforward to get peak memory for 1D k-Wave, so we set it to None
        else:
            binary_name = "kspaceFirstOrder-CUDA" if self.use_gpu else "kspaceFirstOrder-OMP"
            start = default_timer()
            run(
                [
                    f"{self.kwave_path}binaries/{binary_name}",
                    "-i",
                    f"{self.input_filename}",
                    "-o",
                    f"./{self.output_filename}",
                    "-s",
                    str(self.iterations),
                ],
                stdout=DEVNULL,
                stderr=DEVNULL,  # TODO: to get the error message when an OOM error occurs, we can capture stderr and print it in an except block below.
            )
            sim_time = default_timer() - start

        self.iterations = int(self.iterations)
        self.iterations_extra = int(self.iterations_extra)

        if (
            self.iterations_extra == 0
        ):  # if no extra iterations were run, it means the compare_memory_usage flag was set and we only care about the memory usage
            u = None
            with h5py.File(f"{self.output_filename}", "r") as output:
                peak_memory = (
                    float(output.attrs["total_memory_in_use"].decode().split("MB", maxsplit=1)[0]) / 1024
                )  # in GB
            try:
                os.remove(self.output_filename)  # clean up output file
            except OSError:
                pass  # if files are already removed or cannot be removed, ignore the error
            return results_dict(u, self.iterations, sim_time, peak_memory)
        else:
            if self.dimensions == 1:
                u_time_steady = cp.asarray(u_time[:, -self.iterations_extra :].squeeze())
                dt = (
                    0.3 * self.pixel_size / np.min(self.light_speed)
                )  # time step size in seconds, based on CFL condition for 1D (default cfl=0.3 in k-Wave)
            else:
                with h5py.File(f"{self.output_filename}", "r") as output:
                    u_time = output["p"]
                    u_time_steady = cp.asarray(u_time[0, -self.iterations_extra :, :].squeeze().transpose())
                    dt = output["dt"][:].squeeze()
                try:
                    os.remove(self.output_filename)  # clean up output file
                except OSError:
                    pass  # if files are already removed or cannot be removed, ignore the error

            f0 = self.c_ref / self.wavelength
            freqs = np.fft.fftfreq(self.iterations_extra, dt).astype(np.float32)
            f_idx = np.argmin(np.abs(freqs + f0))

            f_err = np.min(np.abs(freqs + f0))  # Error in the center frequency
            f_err_rel = f_err / f0  # Relative error in the center frequency
            assert f_err_rel < 1.0e-6, f"Center frequency error {f_err_rel * 100} %"

            try:
                u_f = cp.fft.fftn(u_time_steady, axes=[-1]) / self.iterations_extra
                u = u_f[..., f_idx].get().astype(np.complex64)
            except cp.cuda.memory.OutOfMemoryError:
                print("Out of GPU memory during FFT. Switching to CPU for FFT...")
                u_time_steady_cpu = cp.asnumpy(u_time_steady)
                u_f_cpu = np.fft.fftn(u_time_steady_cpu, axes=[-1]) / self.iterations_extra
                u = u_f_cpu[..., f_idx].astype(np.complex64)

            u = np.reshape(
                u, self.light_speed.shape, order="F"
            )  # reshape to original permittivity shape, using Fortran order

            peak_memory = None  # Not needed when memory_usage = False

            return results_dict(u, self.iterations, sim_time, peak_memory)

    def __del__(self):
        if getattr(self, "eng", None) is not None:
            try:
                self.eng.quit()
            except Exception:
                pass


# class kWavePythonSolver(Solver):
#     """k-Wave (python) solver class"""

#     def __init__(
#         self,
#         *,
#         sim_size: shape_like,
#         wavelength: float,
#         pixel_size: float,
#         source: Source,
#         boundary_width: float = 0.0,
#         medium: str = "custom",
#         refractive_index_medium1: complex = 1.0 + 0j,
#         refractive_index_medium2: complex | None = None,
#         permittivity: np.ndarray | None = None,
#         pseudo_propagation_distance: float | None = None,
#         periodic: tuple[bool, bool, bool] | None = None,
#         use_gpu: bool = True,
#         data_path: str | None = "examples",
#         **kwargs,
#     ):
#         self.name = "kWave"
#         print(f"Setting up {self.name}...")
#         for key, value in kwargs.items():
#             setattr(self, key, value)
#         super().__init__(
#             medium=medium,
#             sim_size=np.array(sim_size) * um,
#             wavelength=wavelength * um,
#             pixel_size=pixel_size * um,
#             boundary_width=boundary_width * um,
#             refractive_index_medium1=refractive_index_medium1,
#             refractive_index_medium2=refractive_index_medium2,
#             permittivity=permittivity,
#             pseudo_propagation_distance=pseudo_propagation_distance * um,
#             source=source,
#         )

#         if isinstance(self.sim_size, int) or isinstance(self.sim_size, float):
#             self.dimensions = 1
#         elif len(self.sim_size) == 2:
#             self.dimensions = 2
#         elif len(self.sim_size) == 3:
#             self.dimensions = 3
#         else:
#             raise ValueError(f"Invalid simulation size {self.sim_size}; should be 1, 2, or 3-dimensional")

#         self.boundary_width_voxels = 10 if self.dimensions == 3 else 20
#         self.periodic = periodic
#         self.use_gpu = use_gpu
#         self.backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
#         self.data_path = data_path

#         super().set_permittivity()
#         c_ref = 3.0e8  # reference speed of light in vacuum in m/s
#         self.permittivity = c_ref * np.real(
#             self.permittivity
#         )  # k-Wave uses sound speed and density, so convert permittivity to effective sound speed
#         super().get_roi()
#         self.setup_simulation()

#     def setup_simulation(self):
#         self.sources = self.source.generate_source_macromax(
#             self.wavelength,
#             self.pixel_size,
#             self.permittivity.shape,
#             self.backend,
#             tuple(
#                 slice(0, None, None) for _ in range(3)
#             ),  # pass the full domain to the source generation, since k-Wave will handle the absorbing boundaries internally with PML (no need to add them to the permittivity or source)
#         )

#         kgrid = kWaveGrid(self.permittivity.shape, (self.pixel_size,) * self.dimensions)

#         num_periods_record = 12  # number of extra periods to record beyond steady state (to get the Fourier transformed, frequency domain solution)
#         ppw = self.wavelength / self.pixel_size  # points per wavelength
#         PPP = ppw / 0.3  # points per period (default cfl = 0.3)
#         t_end = self.pseudo_propagation_distance / np.min(self.permittivity)  # in seconds (s)
#         f0 = np.max(self.permittivity) / self.wavelength  # center frequency in Hz
#         dt = 1 / (f0 * PPP)  # time step in seconds (s)
#         if self.pseudo_propagation_distance == 0:
#             t_end = dt
#             self.iterations_extra = 0  # number of extra time steps to record beyond steady state
#         kgrid.makeTime(c=self.permittivity, t_end=t_end)
#         self.iterations = kgrid.Nt  # get the default number of time steps
#         if self.pseudo_propagation_distance != 0:
#             # extra periods to run after steady state, to Fourier transform and get the frequency domain solution
#             t_extra = num_periods_record / f0  # extra time to run in seconds (s)
#             self.iterations_extra = int(
#                 np.ceil(t_extra / dt)
#             )  # number of extra time steps to record beyond steady state
#             t_end += t_extra  # update total time to run
#             kgrid.makeTime(c=self.permittivity, t_end=t_end)  # update time array with new t_end

#         medium = kWaveMedium(
#             sound_speed=self.permittivity,  # in m/s
#             density=np.ones_like(
#                 self.permittivity
#             ),  # in kg/m^3 (k-Wave uses density for acoustic simulations, but we set it to 1.0 for electromagnetic analogy)
#         )

#         # Define a point source that is on at all times
#         source = kSource()
#         source.p_mask = self.sources.astype(bool)  # source mask (True where source is present)
#         source_magnitude = self.sources[np.nonzero(self.sources)]  # get the non-zero source magnitude
#         source.p = source_magnitude[..., None] * np.sin(
#             2 * np.pi * f0 * kgrid.t_array
#         )  # source pressure time series in Pa

#         sensor = kSensor()

#         # sensor = kSensor(
#         #     mask=np.ones(self.permittivity.shape, dtype=bool),  # record at all points in the domain
#         #     record=["p"],  # record the pressure field (which is analogous to the electric field in our case)
#         # )

#         # # only record the extra time steps after steady state
#         # if self.pseudo_propagation_distance == 0:
#         #     sensor.record_start_index = kgrid.Nt  # start recording from the end (no recording)
#         # else:
#         #     sensor.record_start_index = kgrid.Nt - int(num_periods_record * PPP) + 1

#         pml_alpha = np.array(
#             [0.0 if p else 2.0 for p in self.periodic[: self.dimensions]]
#         )  # PML alpha values for each dimension; 0 for periodic, 2 (k-Wave default) for non-periodic

#         backend = "cpp"  # use the C++ backend for better performance
#         device = "gpu" if self.use_gpu else "cpu"

#         try:
#             os.remove(f"{self.data_path}/kwave_input.h5")  # clean up input file
#         except OSError:
#             pass  # if files are already removed or cannot be removed, ignore the error

#         self.result = kspaceFirstOrder(
#             kgrid,
#             medium,
#             source,
#             sensor,
#             pml_alpha=pml_alpha,
#             backend=backend,
#             device=device,
#             save_only=True,  # set to True to only save the input file and not run the simulation
#             data_path=self.data_path,
#         )

#     def simulate(
#         self, max_iterations: int | None = None, threshold: float = 1.0e-16, crop_boundaries: bool = True, **kwargs
#     ) -> tuple[np.ndarray, int, float]:
#         print(f"Running {self.name}...")

#         binary_name = "kspaceFirstOrder-CUDA" if self.use_gpu else "kspaceFirstOrder-OMP"
#         binary_path = BINARY_PATH / binary_name

#         start = default_timer()
#         run(
#             [
#                 str(binary_path),
#                 "-i",
#                 self.result["input_file"],
#                 "-o",
#                 self.result["output_file"],
#             ],
#             # stdout=DEVNULL,
#             # stderr=DEVNULL,
#         )
#         sim_time = default_timer() - start
#         output = h5py.File(self.result["output_file"], "r")
#         try:
#             os.remove(self.result["input_file"])  # clean up input file
#             os.remove(self.result["output_file"])  # clean up output file
#         except OSError:
#             pass  # if files are already removed or cannot be removed, ignore the error
#         u_time = output["p"][:].astype(np.complex64).squeeze().transpose()
#         # u_time = np.reshape(
#         #     u_time, (*self.permittivity.shape, -1), order="F"
#         # )  # reshape to original permittivity shape, using Fortran order
#         u_time = np.reshape(
#             u_time, (output["Nx"][:].squeeze(), output["Ny"][:].squeeze(), output["Nt"][:].squeeze()), order="F"
#         )[
#             *self.roi
#         ]  # reshape to original permittivity shape using Fortran order and crop to roi
#         peak_memory = float(output.attrs["total_memory_in_use"].decode().split("MB", maxsplit=1)[0]) / 1024  # in GB

#         self.iterations = int(self.iterations)
#         self.iterations_extra = int(self.iterations_extra)
#         u_time_steady = u_time[..., -self.iterations_extra :]

#         f0 = np.max(self.permittivity) / self.wavelength
#         dt = output["dt"][:].squeeze()
#         freqs = np.fft.fftfreq(self.iterations_extra, dt).astype(np.float32)
#         f_idx = np.argmin(np.abs(freqs + f0))

#         f_err = np.min(np.abs(freqs + f0))
#         assert f_err == 0.0, f"Center frequency error {f_err}"

#         u_f = np.fft.fftn(u_time_steady, axes=[-1])
#         u = u_f[..., f_idx].astype(np.complex64)

#         return results_dict(u, self.iterations, sim_time, peak_memory)


class TDMSSolver(Solver):
    """TDMS solver class"""

    def __init__(
        self,
        *,
        sim_size: shape_like,
        wavelength: float,
        pixel_size: float,
        source: Source,
        boundary_width: float | None = 0.0,
        medium: str = "custom",
        refractive_index_medium1: complex = 1.0 + 0j,
        refractive_index_medium2: complex | None = None,
        permittivity: np.ndarray | None = None,
        pseudo_propagation_distance: float | None = None,
        periodic: tuple[bool, bool, bool] | None = None,
        use_gpu: bool = True,
        filename: str | None = "tdms",
        **kwargs,
    ):
        self.name = "TDMS"
        print(f"Setting up {self.name}...")
        for key, value in kwargs.items():
            setattr(self, key, value)
        # if boundary_width is None:
        #     boundary_width = 10 * wavelength  # boundary width in micrometer (μm)
        super().__init__(
            medium=medium,
            sim_size=np.array(sim_size) * um,
            wavelength=wavelength * um,
            pixel_size=pixel_size * um,
            boundary_width=boundary_width * um,
            refractive_index_medium1=refractive_index_medium1,
            refractive_index_medium2=refractive_index_medium2,
            permittivity=permittivity,
            pseudo_propagation_distance=pseudo_propagation_distance,
            source=source,
        )

        if len(self.sim_size) == 2:
            self.dimensions = 2
        elif len(self.sim_size) == 3:
            self.dimensions = 3
        else:
            raise ValueError(f"Invalid simulation size {self.sim_size}; should be 2 (TE or TM mode), or 3-dimensional")

        self.periodic = periodic
        self.use_gpu = use_gpu
        self.backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
        self.tdms_path = "../TDMS/tdms/tests/system/data/input_generation/matlab/"
        self.input_filename = f"{filename}_input"
        self.output_filename = f"examples/{filename}_output.mat"

        # PML size values in pixels for each dimension; 0 for periodic, TDMS default of 10 for non-periodic
        # self.PMLSize = np.array([0.0 if p else 10.0 for p in self.periodic[: self.dimensions]])
        self.PMLSize = np.array(
            [10.0 for _ in self.periodic]
        )  # PML = 0 give error in TDMS. And any PML size > 0 still gives periodic boundaries?

        super().set_permittivity()
        self.refractive_index = np.sqrt(self.permittivity)  # TDMS uses refractive index
        super().get_roi()
        self.eng = None
        self.setup_simulation()

    def _get_eng(self):
        if self.eng is None:
            if use_engine == "matlab":
                self.eng = matlab.engine.start_matlab()
            elif use_engine == "octave":
                self.eng = octave
            else:
                raise ValueError("Invalid use_engine. Should be 'matlab' or 'octave'")

            self.eng.addpath(self.eng.genpath("examples/"))
        return self.eng

    def setup_simulation(self):
        self.sources = self.source.generate_source_macromax(
            self.wavelength, self.pixel_size, self.refractive_index.shape, self.backend, self.roi
        )

        # Switch the x and z dimensions of the TDMS inputs to get appropriate source propagating in x-direction.
        # Couldn't properly modify the source instead of this workaround.
        self.sim_size = np.ascontiguousarray(np.flip(self.sim_size))
        self.PMLSize = np.ascontiguousarray(np.flip(self.PMLSize))

        eng = self._get_eng()
        self.iterations, self.source_file = eng.setup_tdms_simulation(
            self.sim_size,
            self.wavelength,
            self.pixel_size,
            self.refractive_index,
            self.pseudo_propagation_distance * um,
            self.PMLSize,
            self.dimensions,
            self.input_filename,
            self.tdms_path,
            nargout=2,
            # stdout=StringIO(),
            # stderr=StringIO(),
        )

        self.iterations = int(self.iterations)

    def simulate(self, **kwargs) -> tuple[np.ndarray, int, float]:
        print(f"Running {self.name}...")
        start = default_timer()
        run(["tdms", f"{self.input_filename}.mat", f"{self.output_filename}"])  # , stdout=DEVNULL, stderr=DEVNULL)
        sim_time = default_timer() - start

        with h5py.File(f"{self.output_filename}", "r") as output:
            if self.source.vectorial:
                if self.source.polarization == 0:
                    key = "Ex_out"
                elif self.source.polarization == 1:
                    key = "Ey_out"
                elif self.source.polarization == 2:
                    key = "Ez_out"
                else:
                    raise ValueError("Source vectorial but polarization component incorrect or not defined")
            else:
                key = "Ez_out"
            # print(f"Output component: {key}")
            u = (output[key]["real"] + 1j * output[key]["imag"]).astype(np.complex64)
            # u = np.swapaxes(u, 0, -1).squeeze()
            # for key in list(output.keys()):
            #     print(output[key])  # , output[key].shape)

        # try:
        #     # clean up input file(s)
        #     os.remove(f"{self.input_filename}.mat")
        #     os.remove(f"{self.input_filename}_parameters.m")
        #     os.remove(f"{self.input_filename}_material.mat")
        #     os.remove(f"{self.source_file}.m")

        #     # clean up output file(s)
        #     os.remove(self.output_filename)

        #     # clean up files created always along with output file
        #     os.remove("Cvars.mat")
        #     os.remove("dispersive_aux.mat")
        #     os.remove("kappa.mat")
        # except OSError:
        #     pass  # if files are already removed or cannot be removed, ignore the error

        print(f"TDMS output size: {u.shape}")
        print(f"Expected size: \t{np.array(self.n_size).astype(int)}")
        # assert u.shape == self.n_size, f"shape of u {u.shape} != expected output shape {self.n_size}%"

        return results_dict(u, self.iterations, sim_time)

    def __del__(self):
        if getattr(self, "eng", None) is not None:
            try:
                self.eng.quit()
            except Exception:
                pass


class MacroMaxSolver(Solver):
    """MacroMax solver class"""

    def __init__(
        self,
        *,
        sim_size: shape_like,
        wavelength: float,
        pixel_size: float,
        source: Source,
        boundary_width: float | None = None,
        medium: str = "custom",
        refractive_index_medium1: complex = 1.0 + 0j,
        refractive_index_medium2: complex | None = None,
        permittivity: np.ndarray | None = None,
        pseudo_propagation_distance: float | None = None,
        use_gpu: bool = True,
        **kwargs,
    ):
        self.name = "MacroMax"
        print(f"Setting up {self.name}...")
        for key, value in kwargs.items():
            setattr(self, key, value)
        if boundary_width is None:
            boundary_width = 10 * wavelength  # boundary width in micrometer (μm)
        super().__init__(
            medium=medium,
            sim_size=np.array(sim_size) * um,
            wavelength=wavelength * um,
            pixel_size=pixel_size * um,
            boundary_width=boundary_width * um,
            refractive_index_medium1=refractive_index_medium1,
            refractive_index_medium2=refractive_index_medium2,
            permittivity=permittivity,
            pseudo_propagation_distance=pseudo_propagation_distance,
            source=source,
        )

        if isinstance(self.sim_size, int) or isinstance(self.sim_size, float):
            self.dimensions = 1
        elif len(self.sim_size) == 2:
            self.dimensions = 2
        elif len(self.sim_size) == 3:
            self.dimensions = 3
        else:
            raise ValueError(f"Invalid simulation size {self.sim_size}; should be 1, 2, or 3-dimensional")

        if use_gpu:
            macromax.backend.config(dict(type="torch", device="cuda"))
            self.backend = CupyBackend(np.float32)
        else:
            macromax.backend.config(dict(type="numpy"))
            self.backend = NumpyBackend(np.float32)

        super().set_permittivity()
        super().pad_permittivity()
        self.permittivity = self.permittivity.gather()

        # Grid
        self.grid_shape = self.permittivity.squeeze().shape
        self.grid = macromax.Grid(shape=self.grid_shape, step=self.pixel_size)

        # # absorbing boundary
        # self.bound = macromax.bound.LinearBound(self.grid, thickness=self.boundary_width)
        self.setup_simulation()

    def setup_simulation(self):
        sources = self.source.generate_source_macromax(
            self.wavelength, self.pixel_size, self.permittivity.shape, self.backend, self.roi
        )

        self.solution = macromax.Solution(
            grid=self.grid,
            vectorial=self.source.vectorial,
            vacuum_wavelength=self.wavelength,
            source_distribution=sources,
            epsilon=self.permittivity.squeeze(),
            # bound=self.bound,
            dtype=np.complex64,
        )

        # Compute the pseudo-propagation distance per iteration.
        # It is determined by the decay of the Green's function kernel,
        # which is controlled by the imaginary part of self.solution._Solution__alpha

        # The Green's function kernel decays as exp(-kappa * k0 * r)
        # where kappa = sqrt(self.solution._Solution__alpha.imag) approximately for large distances
        kappa = np.sqrt(self.solution._Solution__alpha.imag)

        # 1/e decay length (where field amplitude drops to 1/e)
        decay_length = 1.0 / (kappa * self.solution.wavenumber * self.solution.wavelength)  # in micrometers (μm)

        # Effective pseudo-propagation distance (often taken as ~2-3 decay lengths)
        # Here we use 2 decay lengths as a conservative estimate
        self.ppd_per_iter = 2.0 * decay_length

    def simulate(
        self, max_iterations: int | None = None, threshold: float = 1.0e-16, crop_boundaries: bool = True, **kwargs
    ) -> tuple[np.ndarray, int, float]:
        print(f"Running {self.name}...")
        if max_iterations is None:
            max_iterations = int(np.ceil(self.pseudo_propagation_distance / self.ppd_per_iter))

        self.solution.E = 0.0

        start = default_timer()
        self.solution = self.solution.solve(callback=lambda s: s.residue > threshold and s.iteration < max_iterations)
        sim_time = default_timer() - start
        u = self.solution.E.squeeze()

        # Only output the same polarization component as the source
        if self.source.vectorial:
            u = u[self.source.position[0], ...]

        # crop the field
        if crop_boundaries:
            # ndim = self.permittivity.ndim  # + source.vectorial  # permittivity dims + if vectorial, polarization dim
            # u = u[*self.roi[:ndim]]
            u = u[*self.roi[: self.dimensions]]

        u = u * 1e12  # Scale to Volt·micrometer^{-1} (V·μm^{-1})

        iterations = self.solution.iteration

        return results_dict(u, iterations, sim_time)


# class WaveSimOldSolver(Solver):
#     """WaveSim (old) solver class for v0.2.0a1 with dispatch"""

#     def __init__(
#         self,
#         *,
#         sim_size: shape_like,
#         wavelength: float,
#         pixel_size: float,
#         source: Source,
#         boundary_width: float | None = None,
#         medium: str = "custom",
#         refractive_index_medium1: complex = 1.0 + 0j,
#         refractive_index_medium2: complex | None = None,
#         permittivity: np.ndarray | None = None,
#         pseudo_propagation_distance: float | None = None,
#         periodic: tuple[bool, bool, bool] | None = None,
#         use_gpu: bool = True,
#         wrapping_correction: bool = False,
#         **kwargs,
#     ):
#         self.name = "WaveSimOld"
#         print(f"Setting up {self.name}...")
#         for key, value in kwargs.items():
#             setattr(self, key, value)
#         if boundary_width is None:
#             boundary_width = 10 * wavelength  # boundary width in micrometer (μm)
#         super().__init__(
#             medium=medium,
#             sim_size=sim_size,
#             wavelength=wavelength,
#             pixel_size=pixel_size,
#             boundary_width=boundary_width,
#             refractive_index_medium1=refractive_index_medium1,
#             refractive_index_medium2=refractive_index_medium2,
#             permittivity=permittivity,
#             pseudo_propagation_distance=pseudo_propagation_distance,
#             source=source,
#         )

#         self.periodic = periodic
#         self.backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
#         self.wrapping_correction = wrapping_correction

#         if isinstance(self.n_size, int) or isinstance(self.n_size, float):
#             self.n_size = (self.n_size, 1, 1)
#         elif isinstance(self.n_size, tuple):
#             for _ in range(3 - len(self.n_size)):
#                 self.n_size = tuple(self.n_size) + (1,)

#         super().set_permittivity()
#         super().pad_permittivity()
#         self.setup_simulation()

#     def setup_simulation(self):
#         self.sources = self.source.generate_source(
#             self.wavelength, self.pixel_size, self.permittivity.shape, self.backend, self.roi
#         )

#         if self.source.vectorial:
#             domain_ = wavesim_old.maxwelldomain.Maxwell
#             # Add polarization dimension to roi
#             self.roi = (slice(None),) + self.roi
#         else:
#             domain_ = wavesim_old.helmholtzdomain.Helmholtz

#         self.periodic = [True, True, True] if not self.wrapping_correction else self.periodic

#         self.domain = domain_(
#             permittivity=self.permittivity,
#             pixel_size=self.pixel_size,
#             wavelength=self.wavelength,
#             periodic=self.periodic,
#         )

#         # temporary workaround. shift should be a scalar irrespective of ndim.
#         # Update: not linked to ndim, but to vectorial (MaxwellDomain) vs scalar (HelmholtzDomain).
#         # Shift is a scalar for vectorial (Maxwell) and tensor for Helmholtz.
#         # TODO To correct in wavesim_py
#         if self.source.vectorial:
#             k0 = np.sqrt((self.domain.shift - 1) / self.domain.scale).real
#         else:
#             k0 = np.sqrt((self.domain.shift.gather()[0, 0, 0] - 1) / self.domain.scale).real
#         c = self.domain.scale
#         self.ppd_per_iter = np.abs(2 * k0 * c)  # pseudo-propagation distance in wavelengths per iteration

#     def simulate(
#         self,
#         max_iterations: int | None = None,
#         threshold: float = 1.0e-16,
#         crop_boundaries: bool = True,
#         alpha: float = 0.75,
#         callback: Optional[Callable] | None = None,
#     ) -> tuple[np.ndarray, int, float]:
#         print(f"Running {self.name}...")
#         if max_iterations is None:
#             max_iterations = int(np.ceil(self.pseudo_propagation_distance / self.ppd_per_iter))

#         start = default_timer()
#         u, iterations, _ = wavesim_old.iteration.preconditioned_richardson(
#             self.domain,
#             self.sources,
#             alpha=alpha,
#             max_iterations=max_iterations,
#             threshold=threshold,
#             callback=callback,
#         )
#         sim_time = default_timer() - start

#         # crop the field
#         if crop_boundaries:
#             u = u[*self.roi].squeeze()

#         # If vectorial (Maxwell), only output the same polarization component as the source
#         if self.source.vectorial:
#             u = u[self.source.position[0], ...]

#         return results_dict(u, iterations, sim_time)


class WaveSimSolver(Solver):
    """WaveSim solver class for version 0.3.0"""

    def __init__(
        self,
        *,
        sim_size: shape_like,
        wavelength: float,
        pixel_size: float,
        source: Source,
        boundary_width: float | None = None,
        medium: str = "custom",
        refractive_index_medium1: complex = 1.0 + 0j,
        refractive_index_medium2: complex | None = None,
        permittivity: np.ndarray | None = None,
        pseudo_propagation_distance: float | None = None,
        periodic: tuple[bool, bool, bool] | None = None,
        use_gpu: bool = True,
        wrapping_correction: bool = False,
        **kwargs,
    ):
        self.name = "WaveSim"
        print(f"Setting up {self.name}...")
        for key, value in kwargs.items():
            setattr(self, key, value)
        if boundary_width is None:
            boundary_width = 10 * wavelength  # boundary width in micrometer (μm)
        super().__init__(
            medium=medium,
            sim_size=sim_size,
            wavelength=wavelength,
            pixel_size=pixel_size,
            boundary_width=boundary_width,
            refractive_index_medium1=refractive_index_medium1,
            refractive_index_medium2=refractive_index_medium2,
            permittivity=permittivity,
            pseudo_propagation_distance=pseudo_propagation_distance,
            source=source,
        )

        self.periodic = periodic
        self.backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
        self.wrapping_correction = wrapping_correction

        if isinstance(self.n_size, int) or isinstance(self.n_size, float):
            self.n_size = (self.n_size, 1, 1)
        elif isinstance(self.n_size, tuple):
            for _ in range(3 - len(self.n_size)):
                self.n_size = tuple(self.n_size) + (1,)

        super().set_permittivity()

        for _ in range(3 - self.permittivity.ndim):
            self.permittivity = np.expand_dims(self.permittivity, axis=-1)

        self.setup_simulation()

    def setup_simulation(self):
        self.medium = Medium(
            permittivity=self.permittivity,
            boundary_widths=self.boundary_width_voxels,
            periodic=self.periodic,
            pixel_size=self.pixel_size,
            backend=self.backend,
        )

        self.roi = self.medium.roi_slices

        self.sources = self.source.generate_source(
            self.wavelength, self.pixel_size, self.medium.permittivity.shape, self.backend, self.roi
        )

        if self.source.vectorial:
            domain_ = wavesim.maxwelldomain.Maxwell
            # Add polarization dimension to roi
            self.roi = (slice(None),) + self.roi
        else:
            domain_ = wavesim.helmholtzdomain.Helmholtz

        self.periodic = [True, True, True] if not self.wrapping_correction else self.periodic

        self.domain = domain_(permittivity=self.medium, wavelength=self.wavelength)

        # temporary workaround. shift should be a scalar irrespective of ndim.
        # Update: not linked to ndim, but to vectorial (MaxwellDomain) vs scalar (HelmholtzDomain).
        # Shift is a scalar for vectorial (Maxwell) and tensor for Helmholtz.
        # TODO To correct in wavesim_py
        # if self.source.vectorial:
        k0 = np.sqrt((self.domain.shift - 1) / self.domain.scale).real
        # else:
        #     k0 = np.sqrt((self.domain.shift.gather()[0, 0, 0] - 1) / self.domain.scale).real
        c = self.domain.scale
        self.ppd_per_iter = np.abs(2 * k0 * c)  # pseudo-propagation distance in wavelengths per iteration

    def simulate(
        self,
        max_iterations: int | None = None,
        threshold: float = 1.0e-16,
        crop_boundaries: bool = True,
        alpha: float = 0.75,
        callback: Optional[Callable] | None = None,
    ) -> tuple[np.ndarray, int, float]:
        print(f"Running {self.name}...")
        if max_iterations is None:
            max_iterations = int(np.ceil(self.pseudo_propagation_distance / self.ppd_per_iter))

        start = default_timer()
        u, iterations, _ = wavesim.iteration.preconditioned_richardson(
            self.domain,
            self.sources,
            alpha=alpha,
            max_iterations=max_iterations,
            threshold=threshold,
            callback=callback,
        )
        sim_time = default_timer() - start

        # crop the field
        if crop_boundaries:
            u = u[*self.roi].squeeze()

        # If vectorial (Maxwell), only output the same polarization component as the source
        if self.source.vectorial:
            u = u[self.source.position[0], ...]

        return results_dict(u, iterations, sim_time)
