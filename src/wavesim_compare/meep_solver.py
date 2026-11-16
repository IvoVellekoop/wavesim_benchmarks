from __future__ import annotations

import os
import sys
import json
import time
import pickle
import shutil
import tempfile
import subprocess
import threading
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence, cast

import meep as mp
import numpy as np
from timeit import default_timer
from wavesim.engine.index_utils import shape_like
from wavesim.engine import NumpyArray, NumpyBackend, SparseArray
from wavesim.utilities.create_source import check_source_parameters
from .solver import Solver
from .source import Source
from .utilities import results_dict

mp.verbosity(0)


def _find_mpi_launcher() -> str:
    """Find an MPI launcher, falling back to PATH if MPIEXEC is stale."""
    configured_launcher = os.environ.get("MPIEXEC", "").strip()
    if configured_launcher:
        launcher = shutil.which(configured_launcher)
        if launcher is not None:
            return launcher
        warnings.warn(
            f"MPIEXEC={configured_launcher!r} does not point to an executable; "
            "falling back to mpirun or mpiexec on PATH.",
            RuntimeWarning,
            stacklevel=2,
        )

    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if launcher is None:
        configured_hint = (
            f" MPIEXEC is set to {configured_launcher!r}, but that executable was not found."
            if configured_launcher
            else ""
        )
        raise RuntimeError(
            "Meep MPI run requested, but neither mpirun nor mpiexec was found on PATH."
            f"{configured_hint} Set MPIEXEC to a valid MPI launcher."
        )
    return launcher


class MeepSolver(Solver):
    """Run simulations with Meep, through an MPI worker or in this process."""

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
        single_process: bool = False,
        eps_averaging: bool = True,
        _mpi_worker: bool = False,
        **kwargs,
    ):
        """Configure a Meep simulation and its MPI worker settings.

        Args:
            sim_size: Physical domain dimensions.
            wavelength: Wavelength in the solver's length units.
            pixel_size: Grid spacing in the same units.
            source: Source specification.
            boundary_width: Absorbing-boundary width; defaults to four
                wavelengths.
            medium: Medium preset or ``"custom"``.
            refractive_index_medium1: Background refractive index.
            refractive_index_medium2: Optional foreground refractive index.
            permittivity: Optional custom permittivity array.
            pseudo_propagation_distance: Optional iteration-limit distance.
            periodic: Periodicity along the three spatial axes.
            single_process: Run in the current process instead of launching an MPI worker.
            _mpi_worker: Whether this instance runs inside the MPI worker.
            **kwargs: Additional solver-specific attributes.
        """
        periodic = (False, False, False) if periodic is None else periodic
        self.single_process = single_process
        self._mpi_worker = _mpi_worker
        self._mpi_process: subprocess.Popen | None = None
        self._mpi_tempdir: tempfile.TemporaryDirectory | None = None
        self._mpi_request_id = 0
        self._mpi_config = {
            "sim_size": sim_size,
            "wavelength": wavelength,
            "pixel_size": pixel_size,
            "source": source,
            "boundary_width": boundary_width,
            "medium": medium,
            "refractive_index_medium1": refractive_index_medium1,
            "refractive_index_medium2": refractive_index_medium2,
            "permittivity": permittivity,
            "pseudo_propagation_distance": pseudo_propagation_distance,
            "periodic": periodic,
            "eps_averaging": eps_averaging,
            **kwargs,
        }
        self.geometry: list = [None]

        self.name = "Meep"
        if (_mpi_worker or single_process) and mp.am_master():
            print(f"Setting up {self.name}...", flush=True)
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

        if not (_mpi_worker or single_process):
            return

        self.resolution = self.wavelength / self.pixel_size
        self.periodic = periodic
        self.eps_averaging = eps_averaging
        self.k_point = (
            False  # default k-point for non-periodic simulations; will be updated if periodicity is specified
        )
        sim_size_values: tuple[float, ...] = tuple(
            float(size) for size in np.atleast_1d(np.asarray(self.sim_size, dtype=float))
        )
        pml_size = [
            2 * self.boundary_width
        ] * 3  # default PML size in all dimensions; will be updated to 0 for periodic dimensions
        self.boundary_layers = []  # initialize boundary layers list

        if isinstance(self.sim_size, int) or isinstance(self.sim_size, float):
            self.dimensions = 1
            size_z = sim_size_values[0]
            self.cell_size_nonpml = mp.Vector3(0.0, 0.0, size_z)
            if self.periodic[0]:
                self.cell_size = mp.Vector3(0.0, 0.0, size_z)
                self.k_point = mp.Vector3(0, 0, 0)  # set k-point for periodicity in x-direction
            else:
                self.cell_size = mp.Vector3(0.0, 0.0, size_z + 2 * self.boundary_width)
                self.boundary_layers = [mp.PML(self.boundary_width)]
        elif len(sim_size_values) == 2:
            self.dimensions = 2
            self.cell_size_nonpml = mp.Vector3(sim_size_values[0], sim_size_values[1], 0.0)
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
            padded_size: tuple[float, ...] = tuple(
                size + padding for size, padding in zip(sim_size_values, pml_size[: self.dimensions])
            )
            self.cell_size = mp.Vector3(padded_size[0], padded_size[1], 0.0)
        elif len(sim_size_values) == 3:
            self.dimensions = 3
            self.cell_size_nonpml = mp.Vector3(sim_size_values[0], sim_size_values[1], sim_size_values[2])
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
            padded_size = tuple(size + padding for size, padding in zip(sim_size_values, pml_size))
            self.cell_size = mp.Vector3(padded_size[0], padded_size[1], padded_size[2])
        else:
            raise ValueError(f"Invalid simulation size {self.sim_size}; should be 1, 2, or 3-dimensional")

        self.nonpml_vol = mp.Volume(center=mp.Vector3(), size=self.cell_size_nonpml)

        self.backend = NumpyBackend(np.float32)

        super().set_permittivity()
        self.set_permittivity()
        super().pad_permittivity()
        self.permittivity = cast(NumpyArray, self.permittivity).gather().squeeze()
        self.roi = (slice(0, None),) * 3
        self.setup_simulation()

    def set_permittivity(self):
        """Convert custom permittivity into Meep geometry and materials."""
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

                if self.dimensions == 1:
                    size = (0, 0, self.sim_size)
                    grid_size = (0, 0, self.n_size[0])
                elif self.dimensions == 2 or self.dimensions == 3:
                    size = self.sim_size
                    grid_size = tuple(self.n_size)

                self.geometry = [
                    mp.Block(
                        size=size,
                        material=mp.MaterialGrid(
                            grid_size=grid_size,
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
            elif self.medium == "fabry_perot":
                assert self.dimensions == 1, "Fabry-Perot medium is only implemented for 1D simulations"
                assert (
                    self.film_start is not None and self.film_end is not None
                ), "For a Fabry-Perot medium, input the start and end positions of the thin film (film_start and film_end)"
                thickness = self.film_end - self.film_start
                self.geometry = [
                    mp.Block(
                        size=(mp.inf, mp.inf, thickness),
                        center=mp.Vector3(z=(-self.sim_size / 2 + self.film_start + thickness / 2)),
                        material=mp.Medium(index=self.refractive_index_medium2),
                    )
                ]

    def setup_simulation(self):
        """Create the Meep simulation and its source objects."""
        sources, self.component = generate_source_meep(
            self.source,
            self.wavelength,
            self.pixel_size,
            np.asarray(self.n_size),
            self.roi,
            component=getattr(self, "component", mp.Ex),  # pass component=mp.Ez for the scalar (TM) equivalent in 2D
        )
        self.sim = mp.Simulation(
            cell_size=self.cell_size,
            resolution=self.resolution,
            geometry=self.geometry,
            sources=sources,
            eps_averaging=self.eps_averaging,
            dimensions=self.dimensions,
            boundary_layers=self.boundary_layers,
            force_complex_fields=True,
            k_point=self.k_point,
            output_single_precision=True,
        )

        # Set the number of time steps to run for based on pseudopropagation distance and estimated pseudo-propagation distance in wavelengths per iteration
        k_m = (np.sqrt(self.permittivity) * 2 * np.pi / self.wavelength).max()  # maximum wavenumber in the simulation
        self.ppd_per_iter = (
            np.abs(np.pi / (4 * k_m * np.sqrt(self.dimensions))) / self.wavelength
        )  # pseudo-propagation distance in wavelengths per iteration

    def simulate(self, max_iterations: int | None = None, **kwargs) -> dict[str, np.ndarray | int | float | None]:
        """Run Meep and return the frequency-domain field and run metrics.

        Args:
            max_iterations: Number of time steps; derived from propagation
                distance when omitted.
            **kwargs: Reserved for backend-specific options.

        Returns:
            A mapping containing the field, iteration count, and simulation
            time.
        """
        if not self._mpi_worker:
            print(f"Running {self.name}...", flush=True)

        if not self._mpi_worker and not self.single_process:
            return self._simulate_persistent_mpi(max_iterations)

        return self._simulate_local(max_iterations)

    def _simulate_local(self, max_iterations: int | None) -> dict[str, np.ndarray | int | float | None]:
        """Run the simulation using this process's Meep instance."""
        self.sim.restart_fields()
        self.sim.clear_dft_monitors()

        # Take the Fourier transform of Ex using add_dft_fields
        dft_obj = self.sim.add_dft_fields([self.component], 1 / self.wavelength, 0, 1, where=self.nonpml_vol)

        if max_iterations is None:
            max_iterations = int(np.ceil(self.pseudo_propagation_distance / self.ppd_per_iter))

        start = default_timer()
        self.sim.run(until=max_iterations)
        sim_time = default_timer() - start

        # Get the electric field data
        # time-domain solver and then dft to get frequency-domain field
        u = self.sim.get_dft_array(dft_obj, self.component, 0)

        # If PyMeep is installed using conda, it is double precision, so the dtype needs to be converted from double to single precision (np.complex128 -> complex64)
        # (for single precision, meep needs to be compiled from source https://meep.readthedocs.io/en/stable/Build_From_Source/ with the correction configuration settings https://meep.readthedocs.io/en/stable/Build_From_Source/#floating-point-precision-of-the-fields-and-materials-arrays)
        if u.dtype != np.complex64:
            u = u.astype(np.complex64)

        # The numerical solution has extra length of 1 or 2 voxels in each dimension, which needs to be cropped
        roi: list[slice] = [slice(None)] * self.dimensions
        for i in range(self.dimensions):
            if (u.shape[i] - self.n_size[i]) == 2:
                roi[i] = slice(1, -1)
            elif (u.shape[i] - self.n_size[i]) == 1:
                roi[i] = slice(0, -1)
            elif (u.shape[i] - self.n_size[i]) == 0:
                roi[i] = slice(None)

        u = u[tuple(roi)]
        assert u.shape == self.n_size, f"shape of u {u.shape} != expected output shape {self.n_size}"

        u *= -1j * 1e-1 * 1.56 / (self.resolution**self.dimensions)

        iterations = self.sim.timestep()

        return results_dict(u, iterations, sim_time)

    def _simulate_persistent_mpi(self, max_iterations: int | None) -> dict[str, np.ndarray | int | float | None]:
        """Request a simulation from the already-running MPI worker."""
        self._ensure_mpi_worker()
        if self._mpi_process is None or self._mpi_process.stdin is None or self._mpi_tempdir is None:
            raise RuntimeError("Meep MPI worker was not initialized correctly")

        self._mpi_request_id += 1
        request_id = self._mpi_request_id
        response_path = Path(self._mpi_tempdir.name) / f"response_{request_id}.pkl"
        command = {
            "action": "simulate",
            "request_id": request_id,
            "max_iterations": max_iterations,
        }
        self._mpi_process.stdin.write(json.dumps(command) + "\n")
        self._mpi_process.stdin.flush()

        while not response_path.exists():
            if self._mpi_process.poll() is not None:
                raise RuntimeError(
                    f"Meep MPI worker exited with code {self._mpi_process.returncode} before returning results"
                )
            time.sleep(0.01)

        with response_path.open("rb") as response_file:
            succeeded, payload = pickle.load(response_file)
        response_path.unlink()
        if not succeeded:
            raise RuntimeError(f"Meep MPI simulation failed: {payload}")
        return payload

    def _ensure_mpi_worker(self) -> None:
        """Launch the persistent MPI worker if it is not running."""
        if self._mpi_process is not None:
            if self._mpi_process.poll() is not None:
                raise RuntimeError(f"Meep MPI worker exited with code {self._mpi_process.returncode}")
            return

        launcher = _find_mpi_launcher()

        self._mpi_tempdir = tempfile.TemporaryDirectory(prefix="wavesim-meep-mpi-")
        worker_path = Path(__file__).with_name("meep_mpi_worker.py")
        config_path = Path(self._mpi_tempdir.name) / "solver_config.pkl"
        ready_path = Path(self._mpi_tempdir.name) / "ready"
        with config_path.open("wb") as config_file:
            pickle.dump(self._mpi_config, config_file)

        self._mpi_process = subprocess.Popen(
            [
                launcher,
                "-np",
                str(self.mpi_ranks),
                sys.executable,
                "-m",
                "mpi4py",
                str(worker_path),
                str(config_path),
                self._mpi_tempdir.name,
                str(ready_path),
            ],
            stdin=subprocess.PIPE,
            text=True,
        )
        while not ready_path.exists():
            if self._mpi_process.poll() is not None:
                raise RuntimeError(f"Meep MPI worker exited during setup with code {self._mpi_process.returncode}")
            time.sleep(0.01)

    def close(self) -> None:
        """Stop the persistent Meep MPI worker and remove its temporary files."""
        process = self._mpi_process
        if process is None:
            return

        if process.poll() is None and process.stdin is not None:
            process.stdin.write(json.dumps({"action": "stop"}) + "\n")
            process.stdin.flush()
            process.stdin.close()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait()

        self._mpi_process = None
        if self._mpi_tempdir is not None:
            self._mpi_tempdir.cleanup()
            self._mpi_tempdir = None

    def __del__(self):
        """Close the MPI worker during object cleanup."""
        if getattr(self, "_mpi_process", None) is not None:
            try:
                self.close()
            except OSError:
                pass

    def simulate_with_memory(
        self, max_iterations: int | None, memory_monitor: Callable[[int], float]
    ) -> tuple[dict[str, np.ndarray | int | float | None], float]:
        """Run Meep under an external process-memory monitor.

        Args:
            max_iterations: Number of time steps.
            memory_monitor: Callable returning memory usage in GiB for a PID.

        Returns:
            A tuple containing simulation results and peak monitored memory.

        Raises:
            RuntimeError: If called from inside the MPI worker.
        """
        if self._mpi_worker:
            raise RuntimeError("Memory-monitored MPI launch must be initiated outside the Meep MPI worker")
        if self.single_process:
            return self._simulate_local_with_memory(max_iterations, memory_monitor)
        return self._launch_mpi(max_iterations, memory_monitor)

    def _simulate_local_with_memory(
        self, max_iterations: int | None, memory_monitor: Callable[[int], float]
    ) -> tuple[dict[str, np.ndarray | int | float | None], float]:
        """Run locally while sampling this process's memory usage."""
        stop_monitoring = threading.Event()
        peak_memory = 0.0
        monitor_errors: list[Exception] = []
        pid = os.getpid()

        def monitor_memory() -> None:
            nonlocal peak_memory
            try:
                while not stop_monitoring.is_set():
                    peak_memory = max(peak_memory, memory_monitor(pid))
                    stop_monitoring.wait(0.01)
                peak_memory = max(peak_memory, memory_monitor(pid))
            except Exception as exc:
                monitor_errors.append(exc)

        monitor_thread = threading.Thread(target=monitor_memory)
        monitor_thread.start()
        try:
            result = self.simulate(max_iterations=max_iterations)
        finally:
            stop_monitoring.set()
            monitor_thread.join()

        if monitor_errors:
            raise monitor_errors[0]
        return result, peak_memory

    def _launch_mpi(
        self, max_iterations: int | None, memory_monitor: Callable[[int], float] | None = None
    ) -> tuple[dict[str, np.ndarray | int | float | None], float]:
        """Launch a one-shot MPI worker and optionally monitor its memory."""
        launcher = _find_mpi_launcher()

        worker_path = Path(__file__).with_name("meep_mpi_worker.py")
        with tempfile.TemporaryDirectory(prefix="wavesim-meep-mpi-") as temp_dir:
            input_path = Path(temp_dir) / "input.pkl"
            output_path = Path(temp_dir) / "output.pkl"
            with input_path.open("wb") as input_file:
                pickle.dump((self._mpi_config, max_iterations), input_file)

            process = subprocess.Popen(
                [
                    launcher,
                    "-np",
                    str(self.mpi_ranks),
                    sys.executable,
                    "-m",
                    "mpi4py",
                    str(worker_path),
                    str(input_path),
                    str(output_path),
                ],
            )
            peak_memory = 0.0
            if memory_monitor is not None:
                while True:
                    peak_memory = max(peak_memory, memory_monitor(process.pid))
                    if process.poll() is not None:
                        break
                    time.sleep(0.01)
            return_code = process.wait()
            if return_code != 0:
                raise RuntimeError(f"Meep MPI worker exited with code {return_code}")
            if not output_path.exists():
                raise RuntimeError("Meep MPI worker completed without writing its result")
            with output_path.open("rb") as output_file:
                result = pickle.load(output_file)
            return result, peak_memory

    def get_meep_epsilon(self):
        """Return the 1D non-PML coordinates and Meep's scalar dielectric."""
        if not (self.single_process or self._mpi_worker):
            raise RuntimeError("get_meep_epsilon requires single_process=True")
        if self.dimensions != 1:
            raise ValueError("This method currently supports only 1D simulations")

        if self.sim.fields is None:
            self.sim.init_sim()

        eps = np.asarray(self.sim.get_array(vol=self.nonpml_vol, component=mp.Dielectric)).reshape(-1)
        _, _, z, _ = self.sim.get_array_metadata(vol=self.nonpml_vol)
        x = np.asarray(z).reshape(-1) + self.sim_size / 2

        if x.size != eps.size:
            raise RuntimeError("Meep dielectric and coordinate lengths differ")
        return x, eps


def generate_source_meep(
    source: Source,
    wavelength: float,
    pixel_size: float,
    n_size: np.ndarray,
    roi: Sequence[slice],
    position: Sequence[float] | None = None,
    shape: int | float | shape_like | None = None,
    component=mp.Ex,
):
    """Convert a shared source specification into Meep source objects.

    Args:
        source: Source specification.
        wavelength: Wavelength in the solver's length units.
        pixel_size: Grid spacing in the same units.
        n_size: Number of grid points along each axis.
        roi: Slices locating the simulation region.
        position: Optional source-position override.
        shape: Optional source-shape override.
        component: Meep electric-field component for scalar sources.

    Returns:
        A pair containing a list of Meep sources and the selected component.

    Raises:
        ValueError: If source geometry or dimensionality is unsupported.
    """
    sim_size = n_size * pixel_size

    p = int(source.position[0]) if source.vectorial else None
    position_array = np.asarray(source.position) if position is None else np.asarray(position)
    source_shape: np.ndarray | None = None
    if shape is None:
        if source.shape is None:
            if source.source_values is not None:
                source_shape = np.asarray(source.source_values.shape, dtype=float) * pixel_size
        else:
            source_shape = np.asarray(source.shape, dtype=float)
    else:
        source_shape = np.asarray(shape, dtype=float)

    check_source_parameters(
        position=position_array,
        shape=cast(shape_like | None, source.shape),
        source_plane=source.source_plane,
    )

    if source.type == "point_source":
        return [
            mp.Source(
                mp.GaussianSource(frequency=1 / wavelength, width=1),  # frequency in micrometer^{-1} (μm^{-1})
                component=component,  # electric field component
                center=mp.Vector3(z=-sim_size / 2 + position_array[0]),
                amplitude=cast(Any, source.amplitude),
            )
        ], component

    sim_size_values: tuple[float, ...] = tuple(float(size) for size in sim_size)
    dimensions = len(sim_size_values)
    x, y, z = 0.0, 0.0, 0.0
    if dimensions == 3:
        x, y, z = (-sim_size_values[0] / 2, -sim_size_values[1] / 2, -sim_size_values[2] / 2)
    elif dimensions == 2:
        x, y = -sim_size_values[0] / 2, -sim_size_values[1] / 2
    elif dimensions == 1:
        x = -sim_size_values[0] / 2
    else:
        raise ValueError("Invalid dimensionality. Problem should be 1, 2, or 3 dimensional")

    source_plane = source.source_plane
    if source_plane is None:
        raise ValueError("source_plane must be specified for sources other than 'point_source'")
    if source_shape is None:
        raise ValueError("shape must be specified for sources other than 'point_source'")
    shape_values = source_shape.reshape(-1)
    if shape_values.size < len(source_plane):
        raise ValueError(f"shape must provide at least {len(source_plane)} extent(s) for plane {source_plane!r}")

    size_values = {"x": 0.0, "y": 0.0, "z": 0.0}
    for axis, extent in zip(source_plane, shape_values):
        size_values[axis] = float(extent)

    center = mp.Vector3(
        x=0.0 if "x" in source_plane else x,
        y=0.0 if "y" in source_plane else y,
        z=0.0 if "z" in source_plane else z,
    )
    size = mp.Vector3(size_values["x"], size_values["y"], size_values["z"])

    if p == 0:
        component = mp.Ex
    elif p == 1:
        component = mp.Ey
    elif p == 2:
        component = mp.Ez
    else:
        source.vectorial = False
        if dimensions == 1:
            component = mp.Ex
        elif dimensions == 2:
            component = mp.Ez
        else:
            raise ValueError("Invalid polarization axis")

    source_values = cast(
        SparseArray,
        source.generate_source(
            wavelength=wavelength,
            pixel_size=pixel_size,
            position=position,
            n_size=n_size,
            roi=roi,
            solver="Meep",
        ),
    ).gather()
    if p is not None:
        source_values = source_values[p, :, :, :]

    if not source.vectorial and dimensions == 2:
        component = mp.Ez
    else:
        component = component

    return [
        mp.Source(
            mp.ContinuousSource(frequency=1 / wavelength),
            component=component,
            center=center,
            size=size,
            amp_data=source_values.astype(np.complex128),
        )
    ], component
