from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder
from kwave import BINARY_PATH

import os
import h5py
import numpy as np
from timeit import default_timer
from subprocess import run
from wavesim.engine.index_utils import shape_like
from wavesim.engine import CupyBackend, NumpyBackend
from .solver import Solver
from .source import Source
from .utilities import um, results_dict


class kWavePythonSolver(Solver):
    """k-Wave (python) solver class"""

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
        data_path: str | None = "examples",
        **kwargs,
    ):
        self.name = "kWave"
        print(f"Setting up {self.name}...")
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

        self.boundary_width_voxels = 10 if self.dimensions == 3 else 20
        self.periodic = periodic
        self.use_gpu = use_gpu
        self.backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
        self.data_path = data_path

        super().set_permittivity()
        c_ref = 3.0e8  # reference speed of light in vacuum in m/s
        self.permittivity = c_ref * np.real(
            self.permittivity
        )  # k-Wave uses sound speed and density, so convert permittivity to effective sound speed
        super().get_roi()
        self.setup_simulation()

    def setup_simulation(self):
        self.sources = self.source.generate_source_macromax(
            self.wavelength,
            self.pixel_size,
            self.permittivity.shape,
            self.backend,
            tuple(
                slice(0, None, None) for _ in range(3)
            ),  # pass the full domain to the source generation, since k-Wave will handle the absorbing boundaries internally with PML (no need to add them to the permittivity or source)
        )

        kgrid = kWaveGrid(self.permittivity.shape, (self.pixel_size,) * self.dimensions)

        num_periods_record = 12  # number of extra periods to record beyond steady state (to get the Fourier transformed, frequency domain solution)
        ppw = self.wavelength / self.pixel_size  # points per wavelength
        PPP = ppw / 0.3  # points per period (default cfl = 0.3)
        t_end = self.pseudo_propagation_distance / np.min(self.permittivity)  # in seconds (s)
        f0 = np.max(self.permittivity) / self.wavelength  # center frequency in Hz
        dt = 1 / (f0 * PPP)  # time step in seconds (s)
        if self.pseudo_propagation_distance == 0:
            t_end = dt
            self.iterations_extra = 0  # number of extra time steps to record beyond steady state
        kgrid.makeTime(c=self.permittivity, t_end=t_end)
        self.iterations = kgrid.Nt  # get the default number of time steps
        if self.pseudo_propagation_distance != 0:
            # extra periods to run after steady state, to Fourier transform and get the frequency domain solution
            t_extra = num_periods_record / f0  # extra time to run in seconds (s)
            self.iterations_extra = int(
                np.ceil(t_extra / dt)
            )  # number of extra time steps to record beyond steady state
            t_end += t_extra  # update total time to run
            kgrid.makeTime(c=self.permittivity, t_end=t_end)  # update time array with new t_end

        medium = kWaveMedium(
            sound_speed=self.permittivity,  # in m/s
            density=np.ones_like(
                self.permittivity
            ),  # in kg/m^3 (k-Wave uses density for acoustic simulations, but we set it to 1.0 for electromagnetic analogy)
        )

        # Define a point source that is on at all times
        source = kSource()
        source.p_mask = self.sources.astype(bool)  # source mask (True where source is present)
        source_magnitude = self.sources[np.nonzero(self.sources)]  # get the non-zero source magnitude
        source.p = source_magnitude[..., None] * np.sin(
            2 * np.pi * f0 * kgrid.t_array
        )  # source pressure time series in Pa

        sensor = kSensor()

        # sensor = kSensor(
        #     mask=np.ones(self.permittivity.shape, dtype=bool),  # record at all points in the domain
        #     record=["p"],  # record the pressure field (which is analogous to the electric field in our case)
        # )

        # # only record the extra time steps after steady state
        # if self.pseudo_propagation_distance == 0:
        #     sensor.record_start_index = kgrid.Nt  # start recording from the end (no recording)
        # else:
        #     sensor.record_start_index = kgrid.Nt - int(num_periods_record * PPP) + 1

        pml_alpha = np.array(
            [0.0 if p else 2.0 for p in self.periodic[: self.dimensions]]
        )  # PML alpha values for each dimension; 0 for periodic, 2 (k-Wave default) for non-periodic

        backend = "cpp"  # use the C++ backend for better performance
        device = "gpu" if self.use_gpu else "cpu"

        try:
            os.remove(f"{self.data_path}/kwave_input.h5")  # clean up input file
        except OSError:
            pass  # if files are already removed or cannot be removed, ignore the error

        self.result = kspaceFirstOrder(
            kgrid,
            medium,
            source,
            sensor,
            pml_alpha=pml_alpha,
            backend=backend,
            device=device,
            save_only=True,  # set to True to only save the input file and not run the simulation
            data_path=self.data_path,
        )

    def simulate(
        self, max_iterations: int | None = None, threshold: float = 1.0e-16, crop_boundaries: bool = True, **kwargs
    ) -> tuple[np.ndarray, int, float]:
        print(f"Running {self.name}...")

        binary_name = "kspaceFirstOrder-CUDA" if self.use_gpu else "kspaceFirstOrder-OMP"
        binary_path = BINARY_PATH / binary_name

        start = default_timer()
        run(
            [
                str(binary_path),
                "-i",
                self.result["input_file"],
                "-o",
                self.result["output_file"],
            ],
            # stdout=DEVNULL,
            # stderr=DEVNULL,
        )
        sim_time = default_timer() - start
        output = h5py.File(self.result["output_file"], "r")
        try:
            os.remove(self.result["input_file"])  # clean up input file
            os.remove(self.result["output_file"])  # clean up output file
        except OSError:
            pass  # if files are already removed or cannot be removed, ignore the error
        u_time = output["p"][:].astype(np.complex64).squeeze().transpose()
        # u_time = np.reshape(
        #     u_time, (*self.permittivity.shape, -1), order="F"
        # )  # reshape to original permittivity shape, using Fortran order
        u_time = np.reshape(
            u_time, (output["Nx"][:].squeeze(), output["Ny"][:].squeeze(), output["Nt"][:].squeeze()), order="F"
        )[
            *self.roi
        ]  # reshape to original permittivity shape using Fortran order and crop to roi
        peak_memory = float(output.attrs["total_memory_in_use"].decode().split("MB", maxsplit=1)[0]) / 1024  # in GB

        self.iterations = int(self.iterations)
        self.iterations_extra = int(self.iterations_extra)
        u_time_steady = u_time[..., -self.iterations_extra :]

        f0 = np.max(self.permittivity) / self.wavelength
        dt = output["dt"][:].squeeze()
        freqs = np.fft.fftfreq(self.iterations_extra, dt).astype(np.float32)
        f_idx = np.argmin(np.abs(freqs + f0))

        f_err = np.min(np.abs(freqs + f0))
        assert f_err == 0.0, f"Center frequency error {f_err}"

        u_f = np.fft.fftn(u_time_steady, axes=[-1])
        u = u_f[..., f_idx].astype(np.complex64)

        return results_dict(u, self.iterations, sim_time, peak_memory)
