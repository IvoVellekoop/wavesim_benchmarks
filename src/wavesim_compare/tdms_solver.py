from __future__ import annotations

import os
import h5py
import shutil
import numpy as np
import importlib.util
from io import StringIO
from typing import Any, Sequence, cast
from scipy.io import savemat
from timeit import default_timer
from subprocess import run, DEVNULL
from wavesim.engine.index_utils import shape_like
from wavesim.engine import CupyBackend, NumpyBackend, SparseArray
from .solver import Solver
from .source import Source
from .utilities import um, results_dict

try:
    matlab_engine: Any = importlib.import_module("matlab.engine")
    use_engine = "matlab"
except Exception as matlab_import_error:
    if importlib.util.find_spec("oct2py") is None:
        raise ImportError(
            "MATLAB engine import failed and Octave's oct2py package is unavailable."
        ) from matlab_import_error
    use_engine = "octave"  # oct2py is imported on first use: importing it starts an Octave session

# Check if TDMS is compiled, and if the TDMS directory with functions used in this class is available. If not, raise an import error.
# Check if a call to tdms is available in the system path by running tdms in cmd. If not, raise an error.
try:
    run(["tdms", "--version"], stdout=DEVNULL, stderr=DEVNULL)
except FileNotFoundError:
    raise ImportError(
        "TDMS executable not found in system path. Please make sure TDMS is installed and added to the system path."
    )
# The TDMS directory should be set in the tdms_path variable below, and should contain the TDMS functions used in this class, including iteratefdtd_matrix.m.
tdms_path = "../TDMS/tdms/tests/system/data/input_generation/matlab/"
if not os.path.exists(tdms_path) or not os.path.exists(os.path.join(tdms_path, "iteratefdtd_matrix.m")):
    raise ImportError(
        f"TDMS path '{tdms_path}' does not exist. Please set the correct path to the TDMS folder in the tdms_solver.py file."
    )


class TDMSSolver(Solver):
    """Run simulations with the TDMS finite-difference solver."""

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
        tdms_path: str | None = tdms_path,
        **kwargs,
    ):
        """Configure a TDMS simulation.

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
            use_gpu: Whether to use the GPU array backend.
            c_ref: Reference wave speed in meters per second.
            filename: Base name for generated input and output files.
            tdms_path: Path to the TDMS MATLAB source directory.
            **kwargs: Additional solver-specific attributes.

        Raises:
            ValueError: If required domain parameters are missing.
            NotImplementedError: If a 2D domain is requested.
        """
        self.name = "TDMS"
        print(f"Setting up {self.name}...")
        if boundary_width is None:
            raise ValueError("boundary_width must be a number for TDMS; use 0.0 to disable it")
        if pseudo_propagation_distance is None:
            raise ValueError("pseudo_propagation_distance is required for TDMS")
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
        self.tdms_path = tdms_path
        self.input_filename = f"examples/{filename}_input"
        self.output_filename = f"examples/{filename}_output"

        # TDMS requires a positive PML size; zero-size PMLs fail during setup.
        self.PMLSize = np.array(
            [10.0 for _ in self.periodic]
        )

        super().set_permittivity()
        if self.permittivity is None:
            raise ValueError("Permittivity must be set before configuring TDMS")
        self.refractive_index = np.sqrt(cast(np.ndarray, self.permittivity))  # TDMS uses refractive index
        super().get_roi()
        self.eng: Any = None
        self.setup_simulation()

    def _get_eng(self):
        """Start and cache the configured MATLAB or Octave session."""
        if self.eng is None:
            if use_engine == "matlab":
                self.eng = matlab_engine.start_matlab()
            elif use_engine == "octave":
                if not os.environ.get("OCTAVE_EXECUTABLE"):
                    octave_cli = shutil.which("octave-cli")
                    if octave_cli:
                        os.environ["OCTAVE_EXECUTABLE"] = octave_cli
                original_library_path = os.environ.get("LD_LIBRARY_PATH")
                if original_library_path is not None:
                    octave_library_paths = [
                        path
                        for path in original_library_path.split(os.pathsep)
                        if path and "matlab" not in [part.lower() for part in os.path.normpath(path).split(os.sep)]
                    ]
                    if octave_library_paths:
                        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(octave_library_paths)
                    else:
                        os.environ.pop("LD_LIBRARY_PATH")

                try:
                    from oct2py import octave
                finally:
                    if original_library_path is None:
                        os.environ.pop("LD_LIBRARY_PATH", None)
                    else:
                        os.environ["LD_LIBRARY_PATH"] = original_library_path
                self.eng = octave
            else:
                raise ValueError("Invalid use_engine. Should be 'matlab' or 'octave'")

            self.eng.addpath(self.eng.genpath("examples/"))
        return self.eng

    def setup_simulation(self):
        """Create the TDMS source, material, and input configuration files."""
        if self.source.source_plane == "yz":
            # Switch the x and z dimensions of the TDMS inputs to get appropriate source propagating in x-direction.
            # Couldn't properly modify the source instead of this workaround.
            # And the source still needs to be transposed in this case
            sim_size = np.ascontiguousarray(np.flip(self.sim_size))
            pml_size = np.ascontiguousarray(np.flip(self.PMLSize))
        elif self.source.source_plane == "xy":
            sim_size = np.asarray(self.sim_size, dtype=float)
            pml_size = self.PMLSize
        else:
            raise NotImplementedError(
                f"Source plane {self.source.source_plane} not implemented yet. Only 'yz' and 'xy' planes are implemented."
            )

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
        elif self.dimensions == 3:
            I, J, K = n_size + (2, 2, 2)  # Add two voxels in every axis so that TDMS output size matches expected size
            dimension = "3"
            pml_size = tuple(pml_size)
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
        assert self.pseudo_propagation_distance is not None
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
        self.source_file = "examples/" + source_name + ".m"
        self.source_data_file = "examples/" + source_name + "_data.mat"
        self.material_file = self.input_filename + "_material_file.mat"

        if self.roi is None:
            raise ValueError("ROI must be set before configuring TDMS")
        sources = generate_source_tdms(
            self.source, self.wavelength, self.pixel_size, self.refractive_index.shape, self.roi
        )

        if self.source.source_plane == "yz":
            sources = sources.T  # transpose to match TDMS input shape (z, y, x) instead of (x, y, z)
        elif self.source.source_plane == "xy":
            # Do nothing
            pass
        else:
            raise NotImplementedError(
                f"Source plane {self.source.source_plane} not implemented yet. Only 'yz' and 'xy' planes are implemented."
            )

        # Pad with PML size in every axis to match proper source input size for TDMS
        sources = np.pad(sources, pad_width=int(self.PMLSize[0]), mode="edge")

        # Pad with two voxels in the beginning of each axis to match proper source input size for TDMS
        sources = np.pad(sources, pad_width=(2, 0), mode="edge")

        # Add 1 voxel to each axis (TDMS adds this 1 voxel somewhere)
        sources = np.pad(sources, pad_width=(0, 1), mode="edge")
        savemat(self.source_data_file, {"source": sources})

        # Get the sorted unique values (unique_array) and the indices of the unique values to reconstruct the original array from the unique array (unique_inverse)
        refractive_index_padded = np.pad(
            self.refractive_index, pad_width=(2, 0), mode="edge"
        )  # Pad with 1 voxel on each side to match TDMS input size
        unique_array, unique_inverse = np.unique(refractive_index_padded, return_inverse=True)

        # Material matrix has 11 columns
        # [0: material_id,
        # 1: refractive_index^2, or real part of the relative permittivity,
        # 2: mu_r, magnetic permeability (always 1 in our case),
        # 3-10: unused]
        # each row of material matrix corresponds to a unique material in the simulation domain
        material_matrix = np.zeros((unique_array.size, 11), dtype=float)
        material_matrix[:, 0] = np.arange(1, unique_array.size + 1)  # material_id
        material_matrix[:, 1] = (
            np.real(unique_array) ** 2
        )  # refractive_index^2, or real part of the relative permittivity
        material_matrix[:, 2] = 1  # mu_r, magnetic permeability

        # Composition matrix is an array of shape (number of voxels) x 4
        # Each row of the matrix has the form [x_index, y_index, z_index, material_id] for each voxel in the simulation domain. Remember that this should follow MATLAB indexing
        if self.medium == "homogeneous":
            composition_matrix = []
        else:
            composition_matrix = np.zeros((unique_inverse.size, 4), dtype=float)
            composition_matrix[:, 0] = np.repeat(np.arange(1, I + 1), J * K)  # x_index (1-indexed)
            composition_matrix[:, 1] = np.tile(np.repeat(np.arange(1, J + 1), K), I)  # y_index (1-indexed)
            composition_matrix[:, 2] = np.tile(np.arange(1, K + 1), I * J)  # z_index (1-indexed)
            composition_matrix[:, 3] = unique_inverse.ravel() + 1  # material_id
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
                    np.min(unique_array**2).real,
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
E{2} = zeros(y1, z1);
E{3} = zeros(y1, z1);

E{2} = data.source;

end
""" % (source_name, self.source_data_file))

        # Use iteratefdtd_matrix to setup the input file(s).
        eng = self._get_eng()
        eng.addpath(eng.genpath(self.tdms_path))
        if use_engine == "octave":
            eng.feval(
                "iteratefdtd_matrix",
                self.parameters_file,  # "input_file" in TDMS
                "filesetup",
                f"{self.input_filename}.mat",  # "outfile" in TDMS
                self.material_file,  # "material_file" in TDMS
                "",
                nout=0,
                stream_handler=StringIO().write,
            )
        else:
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

    def simulate(self, **kwargs) -> dict[str, np.ndarray | int | float | None]:
        """Run TDMS and return the computed field and execution metrics.

        Args:
            **kwargs: Accepted for compatibility with the shared solver API.

        Returns:
            A mapping containing the field, iteration count, and simulation
            time.
        """
        print(f"Running {self.name}...")
        start = default_timer()
        run(
            ["tdms", f"{self.input_filename}.mat", f"{self.output_filename}.mat"],
            stdout=DEVNULL,
            stderr=DEVNULL,
            env={**os.environ, "OMP_NUM_THREADS": str(self.num_threads)},
        )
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
            output_group = cast(h5py.Group, output[key])
            real_output = cast(h5py.Dataset, output_group["real"])
            imag_output = cast(h5py.Dataset, output_group["imag"])
            u = (real_output[...] + 1j * imag_output[...]).astype(np.complex64)

        if self.source.source_plane == "xy":
            # Transpose the output to match the expected output shape
            u = u.transpose(2, 1, 0)
        assert u.shape == self.n_size, f"shape of u {u.shape} != expected output shape {self.n_size}%"

        return results_dict(u, self.iterations, sim_time)

    def __del__(self):
        """Stop the engine and remove generated TDMS input and output files."""
        if getattr(self, "eng", None) is not None:
            try:
                self.eng.quit()
            except Exception:
                pass

        # Clean up all the files generated by TDMS, including the input and output files, to avoid cluttering the working directory.
        try:
            # clean up input file(s)
            os.remove(self.parameters_file)
            os.remove(self.material_file)
            os.remove(self.source_file)
            os.remove(self.source_data_file)
            os.remove(f"{self.input_filename}.mat")

            # clean up output file(s)
            os.remove(f"{self.output_filename}.mat")

            # clean up files created always along with output file
            os.remove("Cvars.mat")
            os.remove("dispersive_aux.mat")
            os.remove("kappa.mat")
        except OSError:
            pass  # if files are already removed or cannot be removed, ignore the error


def generate_source_tdms(
    source: Source,
    wavelength: float,
    pixel_size: float,
    n_size: shape_like,
    roi: Sequence[slice],
    position: Sequence[float] | None = None,
    shape: int | float | shape_like | None = None,
) -> np.ndarray:
    """Generate source data in the layout expected by TDMS.

    Args:
        source: Source specification.
        wavelength: Wavelength in the solver's length units.
        pixel_size: Grid spacing in the same units.
        n_size: Number of grid points along each axis.
        roi: Slices locating the simulation region.
        position: Optional source-position override.
        shape: Optional source-shape override.

    Returns:
        Source values with singleton dimensions removed.
    """
    position_array = np.asarray(source.position, dtype=float)
    position_array[source.vectorial :] *= um
    position = tuple(float(coordinate) for coordinate in position_array)
    position_pixels = tuple(int(coordinate / pixel_size) for coordinate in position_array[source.vectorial :])
    source_shape = np.array(source.shape, dtype=float) * um if source.shape is not None else None

    sources = cast(
        SparseArray,
        source.generate_source(
            wavelength=wavelength,
            pixel_size=pixel_size,
            n_size=n_size,
            roi=roi,
            position=position,
            shape=cast(shape_like | None, source_shape),
            solver="TDMS",
        ),
    ).gather()

    if source.vectorial:
        polarization_axis = int(source.position[0])
        sources = sources[polarization_axis, :, :, :]

    if source.source_plane == "x":
        sources = sources[:, position_pixels[1]]
    elif source.source_plane == "y":
        sources = sources[position_pixels[0], :]
    elif source.source_plane == "z":
        sources = sources[:, :, position_pixels[2]]
    elif source.source_plane == "xy":
        sources = sources[:, :, position_pixels[2]]
    elif source.source_plane == "xz":
        sources = sources[:, position_pixels[1], :]
    elif source.source_plane == "yz":
        sources = sources[position_pixels[0], :, :]

    return sources.squeeze()
