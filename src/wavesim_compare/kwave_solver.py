from __future__ import annotations

import os
import h5py
import cupy as cp
import numpy as np
import importlib
from io import StringIO
from timeit import default_timer
from subprocess import run, DEVNULL, PIPE
from typing import Any, cast
from wavesim.engine.index_utils import shape_like
from wavesim.engine import CupyBackend, NumpyBackend, SparseArray
from .solver import Solver
from .source import Source
from .utilities import um, results_dict

# k-Wave's MATLAB solver is unavailable unless the MATLAB Engine for Python is installed.
try:
    matlab = importlib.import_module("matlab")
    matlab_engine = importlib.import_module("matlab.engine")
except ModuleNotFoundError as error:
    raise ImportError("MATLAB Engine for Python is required to import the k-Wave solver") from error
use_engine = "matlab"


class kWaveSolver(Solver):
    """Run simulations with the k-Wave MATLAB solver."""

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
        """Configure a k-Wave MATLAB simulation.

        Args:
            sim_size: Physical domain dimensions in micrometers.
            wavelength: Wavelength in micrometers.
            pixel_size: Grid spacing in micrometers.
            source: Source specification.
            boundary_width: Absorbing-boundary width in micrometers.
            medium: Medium preset or ``"custom"``.
            refractive_index_medium1: Background refractive index.
            refractive_index_medium2: Optional foreground refractive index.
            permittivity: Optional custom permittivity array.
            pseudo_propagation_distance: Distance used to derive run length.
            periodic: Periodicity along the three spatial axes.
            use_gpu: Whether to use the k-Wave GPU binary.
            c_ref: Reference wave speed in meters per second.
            filename: Base name for generated input and output files.
            **kwargs: Additional solver-specific attributes.

        Raises:
            ValueError: If no propagation distance is supplied or the
                simulation dimensions are unsupported.
        """
        self.name = "kWave"
        print(f"Setting up {self.name}...")
        if pseudo_propagation_distance is None:
            raise ValueError("pseudo_propagation_distance is required for k-Wave")
        if matlab_engine is None:
            raise ImportError("MATLAB Engine for Python is required to use the k-Wave solver")
        periodic = (False, False, False) if periodic is None else periodic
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
            pseudo_propagation_distance=pseudo_propagation_distance * um,
            source=source,
            periodic=periodic,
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
        if self.permittivity is None:
            raise ValueError("Permittivity must be set before configuring k-Wave")
        self.c_ref = c_ref  # reference speed of light in vacuum in m/s
        self.light_speed = c_ref / np.real(
            np.sqrt(cast(np.ndarray, self.permittivity))
        )  # k-Wave uses sound speed and density, so convert permittivity to effective sound (light) speed
        super().get_roi()
        self.eng: Any = None
        self.setup_simulation()

    def _get_eng(self):
        """Start and cache the MATLAB Engine session."""
        if self.eng is None:
            self.eng = matlab_engine.start_matlab()

            self.eng.addpath(self.eng.genpath("examples/"))
            self.kwave_dir = os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "..",
                "k-wave-toolbox-version-1.4.1",
            )
            self.eng.addpath(self.eng.genpath(os.path.abspath(self.kwave_dir)))
        return self.eng

    @staticmethod
    def _matlab_input(value):
        """Convert supported NumPy values to MATLAB Engine-compatible values."""
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            return matlab.double(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        return value

    def setup_simulation(self):
        """Generate source data and create the k-Wave input configuration."""
        position = tuple(
            float(coordinate) if index < self.source.vectorial else float(coordinate) * um
            for index, coordinate in enumerate(self.source.position)
        )
        shape = np.array(self.source.shape) * um if self.source.shape is not None else self.source.shape
        if self.roi is None:
            raise ValueError("ROI must be set before configuring k-Wave")

        self.sources = (
            cast(
                SparseArray,
                self.source.generate_source(
                    wavelength=self.wavelength,
                    pixel_size=self.pixel_size,
                    n_size=self.light_speed.shape,
                    roi=self.roi,
                    backend=self.backend,
                    position=position,
                    shape=cast(shape_like | None, shape),
                ),
            )
            .gather()
            .squeeze()
            .real.astype(np.float32)
        )

        try:
            os.remove(self.input_filename)  # clean up input file
            os.remove(self.output_filename)  # clean up output file
        except OSError:
            pass  # if files are already removed or cannot be removed, ignore the error

        if self.dimensions != 1:
            eng = self._get_eng()
            setup_args = (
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
            )
            if use_engine == "matlab":
                setup_args = tuple(self._matlab_input(value) for value in setup_args)
            self.iterations, self.iterations_extra, self.kwave_path = eng.setup_kwave_simulation(
                *setup_args,
                nargout=3,
                stdout=StringIO(),
                stderr=StringIO(),
            )

    def simulate(
        self, max_iterations: int | None = None, threshold: float = 1.0e-16, crop_boundaries: bool = True, **kwargs
    ) -> dict[str, np.ndarray | int | float | None]:
        """Run k-Wave and return the computed field and execution metrics.

        Args:
            max_iterations: Accepted for interface compatibility; the number
                of time steps is determined during setup.
            threshold: Accepted for interface compatibility; k-Wave does not
                use this convergence threshold.
            crop_boundaries: Accepted for interface compatibility; output
                retains the complete simulation grid.
            **kwargs: Additional compatibility options.

        Returns:
            A mapping containing the field (or ``None`` for timing-only runs),
            iteration count, and simulation time.

        Raises:
            RuntimeError: If the external k-Wave binary fails.
        """
        print(f"Running {self.name}...")
        eng = self._get_eng()
        error = matlab_engine.MatlabExecutionError

        # For 1D simulations, k-Wave has no C++ implementation, so we run the MATLAB code directly. For 2D and 3D, we run the C++ binaries.
        if self.dimensions == 1:
            start = default_timer()
            try:
                setup_args = (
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
                )
                if use_engine == "matlab":
                    setup_args = tuple(self._matlab_input(value) for value in setup_args)
                self.iterations, self.iterations_extra, self.kwave_path, u_time = eng.setup_kwave_simulation(
                    *setup_args,
                    nargout=4,
                    stdout=StringIO(),
                    stderr=StringIO(),
                )
            except error:
                raise MemoryError
            sim_time = default_timer() - start
            u_time = np.asarray(u_time)
        else:
            binary_name = "kspaceFirstOrder-CUDA" if self.use_gpu else "kspaceFirstOrder-OMP"
            start = default_timer()
            completed = run(
                [
                    f"{self.kwave_path}binaries/{binary_name}",
                    "-i",
                    f"{self.input_filename}",
                    "-o",
                    f"./{self.output_filename}",
                    "-s",  # <time_step> time step when data collection begins (default = 1)
                    str(self.iterations),
                    "-t",  # <num_threads> number of CPU threads (default = MAX)
                    str(self.num_threads if not self.use_gpu else 1),
                ],
                stdout=DEVNULL,
                stderr=PIPE,
                text=True,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"{binary_name} exited with code {completed.returncode}\n"
                    f"stderr:\n{completed.stderr}"
                )
            sim_time = default_timer() - start

        self.iterations = int(self.iterations)
        self.iterations_extra = int(self.iterations_extra)

        if (
            self.iterations_extra == 0
        ):  # if no extra iterations were run, it means the compare_memory_usage flag was set and we only care about the memory usage
            u = None
            if self.dimensions != 1:
                try:
                    os.remove(self.output_filename)  # clean up output file
                except OSError:
                    pass  # if files are already removed or cannot be removed, ignore the error
            return results_dict(u, self.iterations, sim_time)
        else:
            if self.dimensions == 1:
                u_time_steady = cp.asarray(u_time[:, -self.iterations_extra :].squeeze())
                dt = float(
                    0.3 * self.pixel_size / np.min(self.light_speed)
                )  # time step size in seconds, based on CFL condition for 1D (default cfl=0.3 in k-Wave)
            else:
                with h5py.File(f"{self.output_filename}", "r") as output:
                    pressure_output = cast(h5py.Dataset, output["p"])
                    dt_output = cast(h5py.Dataset, output["dt"])
                    u_time_steady = cp.asarray(
                        pressure_output[0, -self.iterations_extra :, :].squeeze().transpose()
                    )
                    dt = float(dt_output[:].squeeze())
                try:
                    os.remove(self.output_filename)  # clean up output file
                except OSError:
                    pass  # if files are already removed or cannot be removed, ignore the error

            # Demodulate the time-domain signal to get the steady-state field at the reference frequency f0, using the original FFT convention (freq = -f0 bin, i.e. exp(+2*pi*i*f0*t)). This is done by multiplying the time-domain signal with a complex exponential (phasor) and averaging over the number of iterations.
            f0 = self.c_ref / self.wavelength
            n = self.iterations_extra

            try:
                t = cp.arange(n, dtype=cp.float32) * float(dt)
                phasor = cp.exp(2j * cp.pi * f0 * t)
                u = (u_time_steady @ phasor) / n
                u = u.get().astype(np.complex64)
            except cp.cuda.memory.OutOfMemoryError:
                print("Out of GPU memory during demodulation. Switching to CPU...")
                u_time_steady_cpu = cp.asnumpy(u_time_steady)
                t_cpu = np.arange(n, dtype=np.float32) * float(dt)
                phasor_cpu = np.exp(2j * np.pi * f0 * t_cpu)
                u = np.tensordot(u_time_steady_cpu, phasor_cpu, axes=([-1], [0])) / n
                u = u.astype(np.complex64)

            u = np.reshape(
                u, self.light_speed.shape, order="F"
            )  # reshape to original permittivity shape, using Fortran order

            return results_dict(u, self.iterations, sim_time)

    def __del__(self):
        """Close the MATLAB Engine session when the solver is collected."""
        eng = getattr(self, "eng", None)
        if eng is not None:
            try:
                eng.quit()
            except Exception:
                pass
