import os
import h5py
import cupy as cp
import numpy as np
from io import StringIO
from timeit import default_timer
from subprocess import run, DEVNULL
from wavesim.engine.index_utils import shape_like
from wavesim.engine import CupyBackend, NumpyBackend
from .solver import Solver
from .source import Source
from .utilities import um, results_dict

try:
    import matlab.engine

    use_engine = "matlab"
except ModuleNotFoundError:
    from oct2py import octave

    use_engine = "octave"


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
        position = np.asarray(self.source.position)
        position[self.source.vectorial :] = position[self.source.vectorial :] * um
        shape = np.array(self.source.shape) * um if self.source.shape is not None else self.source.shape

        self.sources = (
            self.source.generate_source(
                wavelength=self.wavelength,
                pixel_size=self.pixel_size,
                n_size=self.light_speed.shape,
                roi=self.roi,
                backend=self.backend,
                position=position,
                shape=shape,
            )
            .gather()
            .squeeze()
            .astype(np.float32)
        )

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
