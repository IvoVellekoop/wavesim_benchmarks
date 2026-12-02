from __future__ import annotations

import os
import h5py
import cupy as cp
import numpy as np
from timeit import default_timer
from subprocess import run, DEVNULL
from typing import Optional, Union, cast
from kwave import BINARY_PATH
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder
from wavesim.engine.index_utils import shape_like
from wavesim.engine import CupyBackend, NumpyBackend, SparseArray
from .solver import Solver
from .source import Source
from .utilities import um, results_dict


class kWavePythonSolver(Solver):
    """Run 2D or 3D simulations with the k-Wave Python interface."""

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
        refractive_index_medium2: Optional[complex] = None,
        permittivity: Optional[np.ndarray] = None,
        pseudo_propagation_distance: Optional[float] = None,
        periodic: Optional[tuple[bool, bool, bool]] = None,
        use_gpu: bool = True,
        c_ref: float = 299792458,  # reference speed of light in vacuum in m/s
        filename: Optional[str] = "kwave_python",
        **kwargs,
    ):
        """Configure a k-Wave Python simulation.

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
            filename: Base name for the generated input/output directory.
            **kwargs: Additional solver-specific attributes.

        Raises:
            ValueError: If no propagation distance is supplied or the
                simulation is not 2D or 3D.
        """
        self.name = "kWavePython"
        print(f"Setting up {self.name}...")
        if pseudo_propagation_distance is None:
            raise ValueError("pseudo_propagation_distance is required for k-Wave")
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
        )

        if isinstance(self.sim_size, int) or isinstance(self.sim_size, float):
            self.dimensions = 1
        elif len(self.sim_size) == 2:
            self.dimensions = 2
        elif len(self.sim_size) == 3:
            self.dimensions = 3
        else:
            raise ValueError(f"Invalid simulation size {self.sim_size}; should be 1, 2, or 3-dimensional")
        if self.dimensions == 1:
            raise ValueError(f"{self.name} supports only 2D and 3D simulations (the C++ binaries have no 1D mode)")

        self.periodic = periodic
        self.use_gpu = use_gpu
        self.backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
        # k-Wave names its files kwave_input.h5 and kwave_output.h5 inside data_path, so use a dedicated directory
        self.data_path = f"examples/{filename}"
        os.makedirs(self.data_path, exist_ok=True)
        self.input_filename = f"{self.data_path}/kwave_input.h5"
        self.output_filename = f"{self.data_path}/kwave_output.h5"

        # PML size values in pixels for each dimension; 0 for periodic, k-Wave default for non-periodic (20 for 2D, 10 for 3D)
        self.PMLSize = tuple(0 if p else (20 if self.dimensions < 3 else 10) for p in self.periodic[: self.dimensions])

        super().set_permittivity()
        if self.permittivity is None:
            raise ValueError("Permittivity must be set before configuring k-Wave")
        self.c_ref = c_ref  # reference speed of light in vacuum in m/s
        self.light_speed = c_ref / np.real(
            np.sqrt(cast(np.ndarray, self.permittivity))
        )  # k-Wave uses sound speed and density, so convert permittivity to effective sound (light) speed
        super().get_roi()
        self.setup_simulation()

    def setup_simulation(self):
        """Construct k-Wave grids, source signals, and input files."""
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
                    solver="kWavePython",
                ),
            )
            .gather()
            .squeeze()
            .real.astype(np.float32)
        )

        kgrid = kWaveGrid(self.sources.shape, (self.pixel_size,) * self.dimensions)

        num_periods_record = (
            12  # number of extra periods to record beyond steady state (to get the frequency domain solution)
        )
        ppw = self.wavelength / self.pixel_size  # points per wavelength
        PPP = ppw / 0.3  # points per period (default cfl = 0.3)
        min_speed = float(np.min(self.light_speed))
        assert self.pseudo_propagation_distance is not None
        t_end = self.pseudo_propagation_distance / min_speed  # in seconds (s)

        max_speed = float(np.max(self.light_speed))
        f0 = max_speed / self.wavelength  # center frequency in Hz
        dt = 1 / (f0 * PPP)  # time step in seconds (s)
        if self.pseudo_propagation_distance == 0:
            t_end = dt
            self.iterations_extra = 0  # no extra time steps to record
        kgrid.makeTime(c=self.light_speed, t_end=t_end)
        self.iterations = int(kgrid.Nt)
        if self.pseudo_propagation_distance > 0:
            interations_steady = int(kgrid.Nt)  # get the default number of time steps for a steady-state solution

            # extra periods to run after steady state, to Fourier transform and get the frequency domain solution
            t_extra = num_periods_record * PPP * dt  # in seconds (s)
            t_end += t_extra  # in seconds (s)

            kgrid.makeTime(c=self.light_speed, t_end=t_end)

            self.iterations_extra = (
                int(kgrid.Nt) - interations_steady
            )  # number of extra time steps to run after steady state
            self.iterations = (
                int(kgrid.Nt) - self.iterations_extra
            )  # number of time steps to run until steady state (and where the recording starts)

        medium = kWaveMedium(
            sound_speed=self.light_speed,  # in m/s
            density=np.ones_like(self.light_speed),  # k-Wave uses density for acoustic simulations; 1.0 for EM analogy
        )

        # Define a source that is on at all times, with the source magnitude at the non-zero source positions
        source = kSource()
        source.p_mask = self.sources != 0
        source_magnitude = self.sources.ravel(order="F")[source.p_mask.ravel(order="F")]
        f_source = self.c_ref / self.wavelength  # source frequency, irrespective of the medium properties
        time_array = cast(np.ndarray, kgrid.t_array)
        setattr(source, "p", source_magnitude[:, None] * np.sin(2 * np.pi * f_source * time_array.reshape(1, -1)))

        sensor = kSensor(
            mask=np.ones(self.sources.shape, dtype=bool), record=["p"]
        )  # record the pressure in the entire domain

        pml_alpha = tuple(0.0 if p == 0 else 2.0 for p in self.PMLSize)  # 0 for periodic, 2 (k-Wave default) otherwise

        try:
            os.remove(self.input_filename)  # clean up input file (k-Wave appends to existing files)
            os.remove(self.output_filename)  # clean up output file
        except OSError:
            pass  # if files are already removed or cannot be removed, ignore the error

        self.result = kspaceFirstOrder(
            kgrid,
            medium,
            source,
            sensor,
            pml_size=self.PMLSize,
            pml_alpha=pml_alpha,
            pml_inside=False,
            backend="cpp",
            device="gpu" if self.use_gpu else "cpu",
            save_only=True,  # only write the input file; the simulation is run in simulate()
            data_path=self.data_path,
        )

    def simulate(
        self, max_iterations: Optional[int] = None, threshold: float = 1.0e-16, crop_boundaries: bool = True, **kwargs
    ) -> dict[str, Optional[Union[np.ndarray, int, float]]]:
        """Run the prepared k-Wave simulation.

        Args:
            max_iterations: Accepted for interface compatibility; the number
                of time steps is determined during setup.
            threshold: Accepted for interface compatibility; k-Wave does not
                use this convergence threshold.
            crop_boundaries: Accepted for interface compatibility; output
                retains the complete sensor grid.
            **kwargs: Additional compatibility options.

        Returns:
            A mapping containing the field (or ``None`` for timing-only runs),
            iteration count, and simulation time.
        """
        print(f"Running {self.name}...")

        binary_name = "kspaceFirstOrder-CUDA" if self.use_gpu else "kspaceFirstOrder-OMP"
        start = default_timer()
        completed = run(
            [
                str(BINARY_PATH / binary_name),
                "-i",
                self.input_filename,
                "-o",
                self.output_filename,
                "-s",  # <time_step> time step when data collection begins (default = 1)
                str(self.iterations),
                "-t",  # <num_threads> number of CPU threads (default = MAX)
                str(self.num_threads if not self.use_gpu else 1),
            ],
            capture_output=True,
            text=True,
        )
        sim_time = default_timer() - start

        if completed.returncode != 0:
            raise RuntimeError(
                f"{binary_name} exited with code {completed.returncode}\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )

        if self.iterations_extra == 0:
            # no extra iterations were run, so only the simulation time (and memory usage) matter
            u = None
            try:
                os.remove(self.output_filename)  # clean up output file
            except OSError:
                pass  # if files are already removed or cannot be removed, ignore the error
        else:
            with h5py.File(self.output_filename, "r") as output:
                pressure_output = cast(h5py.Dataset, output["p"])
                dt_output = cast(h5py.Dataset, output["dt"])
                u_time_steady = cp.asarray(pressure_output[0, -self.iterations_extra :, :].squeeze().transpose())
                dt = float(dt_output[:].squeeze())
            try:
                os.remove(self.output_filename)  # clean up output file
            except OSError:
                pass  # if files are already removed or cannot be removed, ignore the error

            # Demodulate the time-domain signal to get the steady-state field at the reference frequency f0, using the original FFT convention (freq = -f0 bin, i.e. exp(+2*pi*i*f0*t)). This is done by multiplying the time-domain signal with a complex exponential (phasor) and averaging over the number of iterations.
            f0 = self.c_ref / self.wavelength
            n = self.iterations_extra

            try:
                t = (self.iterations + cp.arange(n, dtype=cp.float64)) * float(
                    dt
                )  # use the actual start time of the last n samples to avoid phase errors in the demodulation
                phasor = cp.exp(2j * cp.pi * f0 * t)
                u = (u_time_steady @ phasor) / n
                u = u.get().astype(np.complex64)
            except cp.cuda.memory.OutOfMemoryError:
                print("Out of GPU memory during demodulation. Switching to CPU...")
                u_time_steady_cpu = cp.asnumpy(u_time_steady)
                t_cpu = (self.iterations + np.arange(n, dtype=np.float64)) * float(
                    dt
                )  # use the actual start time of the last n samples to avoid phase errors in the demodulation
                phasor_cpu = np.exp(2j * np.pi * f0 * t_cpu)
                u = np.tensordot(u_time_steady_cpu, phasor_cpu, axes=([-1], [0])) / n
                u = u.astype(np.complex64)

            u = np.reshape(
                u, self.light_speed.shape, order="F"
            )  # reshape to original permittivity shape, using Fortran order

        return results_dict(u, self.iterations, sim_time)
