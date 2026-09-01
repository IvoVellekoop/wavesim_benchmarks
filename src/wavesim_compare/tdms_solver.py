import os
import h5py
import numpy as np
from io import StringIO
from typing import Sequence
from scipy.io import savemat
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
        c_ref: float = 299792458,  # reference speed of light in vacuum in m/s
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
            pseudo_propagation_distance=pseudo_propagation_distance * um,
            source=source,
        )

        if len(self.sim_size) == 2:
            self.dimensions = 2
            raise NotImplementedError("TDMS 2D solver not implemented yet. Only 3D solver is implemented.")
        elif len(self.sim_size) == 3:
            self.dimensions = 3
        else:
            raise ValueError(f"Invalid simulation size {self.sim_size}; should be 2 (TE or TM mode), or 3-dimensional")

        self.periodic = periodic
        self.use_gpu = use_gpu
        self.c_ref = c_ref  # reference speed of light in vacuum in m/s
        self.backend = CupyBackend(np.float32) if self.use_gpu else NumpyBackend(np.float32)
        self.tdms_path = "../TDMS/tdms/tests/system/data/input_generation/matlab/"
        self.input_filename = f"examples/{filename}_input"
        self.output_filename = f"examples/{filename}_output"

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
        # Switch the x and z dimensions of the TDMS inputs to get appropriate source propagating in x-direction.
        # Couldn't properly modify the source instead of this workaround.
        sim_size = np.ascontiguousarray(np.flip(self.sim_size))
        pml_size = np.ascontiguousarray(np.flip(self.PMLSize))

        if self.dimensions not in (2, 3):
            raise ValueError(f"Incorrect number of dimensions ({self.dimensions}). Should be 2 (TE or TM mode), or 3.")
        if sim_size.size != self.dimensions or pml_size.size != self.dimensions:
            raise ValueError("sim_size and pml_size must match self.dimensions")
        if self.refractive_index.ndim != self.dimensions:
            raise ValueError("refractive_index must have one axis per simulation dimension")

        n_size = np.round(sim_size / self.pixel_size).astype(int)
        if self.dimensions == 2:
            I, K = n_size + (2, 2)  # Add two voxels in every axis so that TDMS output size matches expected size
            J = 0
            dimension = "TE"
            pml_size = (pml_size[0], 0.0, pml_size[1])
            material_shape = (I, 1, K)
        elif self.dimensions == 3:
            I, J, K = n_size + (2, 2, 2)  # Add two voxels in every axis so that TDMS output size matches expected size
            dimension = "3"
            pml_size = tuple(pml_size)
            material_shape = (I, J, K)
        else:
            raise ValueError(f"Incorrect number of dimensions ({self.dimensions}). Should be 2 (TE or TM mode), or 3.")

        max_speed = np.max(self.c_ref / np.abs(self.refractive_index))
        # Set time step dt
        # Option 1: based on TDMS documentation and examples (larger dt, and CFL > 0.3)
        # if self.dimensions == 2:
        #     dt = 2 / np.pi / (np.sqrt(2) / self.pixel_size * max_speed) * 0.95
        # elif self.dimensions == 3:
        #     dt = 2 / np.pi / (np.sqrt(3) / self.pixel_size * max_speed) * 0.95
        # else:
        #     raise ValueError(f"Incorrect number of dimensions ({self.dimensions}). Should be 2 (TE or TM mode), or 3.")

        # Option 2: based on k-Wave documentation (smaller dt, and CFL ~ 0.3 like in k-Wave. Makes for a fairer comparison with PSTD in scalar and vector case)
        cfl = 0.3
        dt = cfl * self.pixel_size / max_speed

        min_speed = np.min(self.c_ref / np.abs(self.refractive_index))
        t_end = self.pseudo_propagation_distance / min_speed  # time to run the iterations for, in seconds (s)
        # number of iterations to propagate the distance "self.pseudo_propagation_distance"
        self.iterations = int(np.ceil(t_end / dt)) * 4  # workaround instead of the option below
        total_iterations = self.iterations

        # The below option does not work (for now), since runmode = 'analyse' in TDMS does not work.
        # So instead using the above option of 4x the iterations, as the error stays the same beyond that
        # (checked for the vector_freespace.py example. check with other examples too).

        # # extra periods to run after steady state, to Fourier transform and get the frequency domain solution
        # PPP = self.wavelength / self.pixel_size / cfl  # points per period (default cfl = 0.3)
        # num_periods_record = 12  # number of extra periods to record beyond steady state
        # t_extra = num_periods_record * PPP * dt  # in seconds (s)
        # self.iterations_extra = t_extra / dt
        # t_end = t_end + t_extra  # in seconds (s)

        # # total iterations to run the simulation for
        # total_iterations = int(np.ceil(t_end / dt))

        self.parameters_file = self.input_filename + "_parameters.m"
        source_name = self.source.type
        self.source_file = source_name + ".m"
        self.source_data_file = source_name + "_data.mat"
        self.material_file = self.input_filename + "_material_file.mat"

        sources = generate_source_tdms(
            self.source, self.wavelength, self.pixel_size, self.refractive_index.shape, self.roi
        ).T  # transpose to match TDMS input shape (z, y, x) instead of (x, y, z)

        # Pad with PML size (+1 voxel on each side, as above) in every axis to match proper source input size for TDMS
        sources = np.pad(sources, pad_width=int(self.PMLSize[0] + 1), mode="edge")

        # Add 1 voxel to each axis (TDMS adds this 1 voxel somewhere)
        sources = np.pad(sources, pad_width=(1, 0), mode="edge")
        savemat(self.source_data_file, {"source": sources})

        unique_indices, inverse = np.unique(self.refractive_index, return_inverse=True)
        material_matrix = np.zeros((unique_indices.size, 11), dtype=np.complex64)
        material_matrix[:, 0] = np.arange(1, unique_indices.size + 1)
        material_matrix[:, 1] = unique_indices**2
        material_matrix[:, 2] = 1
        # composition_matrix = np.zeros(material_shape + (unique_indices.size,))
        # composition_matrix.reshape(-1, unique_indices.size)[np.arange(inverse.size), inverse] = 1
        if self.medium == "homogeneous":
            composition_matrix = []
        savemat(self.material_file, {"material_matrix": material_matrix, "composition_matrix": composition_matrix})

        # define elements of cell array outputs_array
        filename = self.output_filename + "_field.m"
        indextype = "global"
        beginpoint = (0, 0, 0)
        endpoint = (I, J, K)
        components = "y"
        writemethod = "accumulate"

        interfaces = ((0, 0), (I, 0), (0, 0), (J, 0), (0, 1), (K, 0))
        with open(self.parameters_file, "w") as file:
            file.write(
                """%% Auto-generated TDMS input file
%% Characteristic quantities
lambda = %.15e;
use_bli = 0;
use_pstd = 1;
dimension = '%s';
I = %d;
J = %d;
K = %d;
multilayer = [];
epsr = %.15e;
mur = 1;
delta = struct();
delta.x = %.15e;
delta.y = %.15e;
delta.z = %.15e;
compactsource = 1;
f_an = %.15e;
interface = struct();
interface.I0 = [%d %d];
interface.I1 = [%d %d];
interface.J0 = [%d %d];
interface.J1 = [%d %d];
interface.K0 = [%d %d];
interface.K1 = [%d %d];
efname = '%s';
hfname = '';
illorigin = [%d %d %d];
z_launch = 0;
wavelengthwidth = 1.2e-7;
sourcemode = 'pulsed';
runmode = 'complete'; %% runmode = 'analyse'; %% 
dt = %.15e;
Nt = %d;
outputs_array = {}; %% outputs_array = {{'%s', '%s', [%d %d %d], [%d %d %d], '%s', '%s' }}; %% 
exphasorsvolume = 1;
exphasorssurface = 0;
phasorsurface = [5 I-5 5 J-5 5 K-5];
exdetintegral = 0;
n = 4;
R0 = 1e-7;
kappa_max = 1;
Dxl = %d;
Dxu = %d;
Dyl = %d;
Dyu = %d;
Dzl = %d;
Dzu = %d;
"""
                % (
                    self.wavelength,
                    dimension,
                    I,
                    J,
                    K,
                    np.min(unique_indices**2),
                    self.pixel_size,
                    self.pixel_size,
                    self.pixel_size,
                    self.c_ref / self.wavelength,
                    *interfaces[0],
                    *interfaces[1],
                    *interfaces[2],
                    *interfaces[3],
                    *interfaces[4],
                    *interfaces[5],
                    source_name,
                    I // 2,
                    J // 2,
                    K // 2,
                    dt,
                    total_iterations,
                    filename,
                    indextype,
                    *beginpoint,
                    *endpoint,
                    components,
                    writemethod,
                    *pml_size,
                    *pml_size,
                )
            )
        with open(self.source_file, "w") as file:
            file.write("""function [E] = %s(X,Y,Z)
                %% Auto-generated TDMS plane wave source file
                data = load('%s');
                [y1, z1] = size(X);
                assert(isequal(size(X), size(data.source)), 'Source data size does not match the expected size');
                E = cell(1, 3);
                E{1} = zeros(y1, z1);
                E{2} = ones(y1, z1);
                E{3} = zeros(y1, z1);

                E{2} = data.source;

                end
                """ % (source_name, self.source_data_file))

        # Use iteratefdtd_matrix to setup the input file(s).
        eng = self._get_eng()
        self.eng.addpath(self.eng.genpath(self.tdms_path))
        eng.iteratefdtd_matrix(
            self.parameters_file,  # "input_file" in TDMS
            "filesetup",
            f"{self.input_filename}.mat",  # "outfile" in TDMS
            self.material_file,  # "material_file" in TDMS
            "",
            nargout=0,
            stdout=StringIO(),
            stderr=StringIO(),
        )

    def simulate(self, **kwargs) -> tuple[np.ndarray, int, float]:
        print(f"Running {self.name}...")
        start = default_timer()
        run(["tdms", f"{self.input_filename}.mat", f"{self.output_filename}.mat"], stdout=DEVNULL, stderr=DEVNULL)
        sim_time = default_timer() - start

        with h5py.File(f"{self.output_filename}.mat", "r") as output:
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
            u = (output[key]["real"] + 1j * output[key]["imag"]).astype(np.complex64)

        # Clean up all the files generated by TDMS, including the input and output files, to avoid cluttering the working directory.
        try:
            # clean up input file(s)
            os.remove(self.parameters_file)
            os.remove(f"{self.input_filename}.mat")
            os.remove(self.material_file)
            os.remove(self.source_file)
            os.remove(self.source_data_file)

            # clean up output file(s)
            os.remove(f"{self.output_filename}.mat")

            # clean up files created always along with output file
            os.remove("Cvars.mat")
            os.remove("dispersive_aux.mat")
            os.remove("kappa.mat")
        except OSError:
            pass  # if files are already removed or cannot be removed, ignore the error

        assert u.shape == self.n_size, f"shape of u {u.shape} != expected output shape {self.n_size}%"

        return results_dict(u, self.iterations, sim_time)

    def __del__(self):
        if getattr(self, "eng", None) is not None:
            try:
                self.eng.quit()
            except Exception:
                pass


def generate_source_tdms(
    source: Source,
    wavelength: float,
    pixel_size: float,
    n_size: shape_like,
    roi: shape_like,
    position: Sequence[float] | None = None,
    shape: int | float | shape_like | None = None,
) -> np.ndarray:
    """Generate the source for TDMS solver."""
    position = np.asarray(source.position)
    position[source.vectorial :] = position[source.vectorial :] * um
    shape = np.array(source.shape) * um if source.shape is not None else source.shape

    sources = source.generate_source(
        wavelength=wavelength,
        pixel_size=pixel_size,
        n_size=n_size,
        roi=roi,
        position=position,
        shape=shape,
    )

    if source.vectorial:
        sources = sources[source.polarization, :, :, :]
        position_ = position[source.vectorial :]

    if source.source_plane == "x":
        sources = sources[:, position_[1]]
    elif source.source_plane == "y":
        sources = sources[position_[0], :]
    elif source.source_plane == "z":
        sources = sources[:, :, position_[2]]
    elif source.source_plane == "xy":
        sources = sources[:, :, position_[2]]
    elif source.source_plane == "xz":
        sources = sources[:, position_[1], :]
    elif source.source_plane == "yz":
        sources = sources[position_[0], :, :]

    return sources.gather().squeeze()
