from __future__ import annotations

import numpy as np
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence
from scipy.special import exp1
from scipy.signal.windows import tukey

try:
    from diskcache import Cache
except ModuleNotFoundError:
    cache = None
else:
    cache = Cache("cachedir")

use_engine: str | None = None
_engine_checked = False


def _initialize_engine() -> None:
    """Select an installed engine without loading MATLAB's native modules here."""
    global _engine_checked, use_engine
    if _engine_checked:
        return

    try:
        matlab_engine_spec = importlib.util.find_spec("matlab.engine")
    except ModuleNotFoundError:
        matlab_engine_spec = None

    if matlab_engine_spec is not None:
        use_engine = "matlab"
    else:
        # oct2py starts an Octave session as soon as it is imported, so only detect it here.
        use_engine = "octave" if importlib.util.find_spec("oct2py") is not None else None
        if use_engine is None:
            print("Warning: Neither MATLAB nor Octave is available. The get_matscat_solution function will not work.")

    _engine_checked = True


def _run_matlab_matscat(
    radius: float,
    n_material: float,
    n_background: float,
    wavelength: float,
    x_r: np.ndarray,
    y_r: np.ndarray,
    z_r: np.ndarray,
    sphere: bool,
) -> np.ndarray:
    """Run MATLAB Engine in a fresh process to isolate its native libraries."""
    worker_path = Path(__file__).with_name("matlab_matscat_worker.py")
    with tempfile.TemporaryDirectory(prefix="wavesim-matscat-") as temp_dir:
        temp_path = Path(temp_dir)
        coordinates_path = temp_path / "coordinates.npz"
        result_path = temp_path / "result.npy"
        np.savez(coordinates_path, x=x_r, y=y_r, z=z_r)
        request = json.dumps(
            {
                "radius": float(radius),
                "n_material": float(n_material),
                "n_background": float(n_background),
                "wavelength": float(wavelength),
                "sphere": sphere,
            }
        )
        result = subprocess.run(
            [
                sys.executable,
                str(worker_path),
                request,
                json.dumps(sys.path),
                str(coordinates_path),
                str(result_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            details = result.stderr.strip() or result.stdout.strip()
            message = f"MATLAB MatScat worker exited with status {result.returncode}."
            if details:
                message = f"{message}\n{details}"
            raise RuntimeError(message)
        return np.load(result_path, allow_pickle=False)

## Mie sphere
def _coordinate_ranges(
    n_size: Sequence[int],
    pixel_size: float,
    center: Sequence[float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build broadcastable coordinate arrays centered on an object.

    Args:
        n_size: Number of grid points along each axis, ordered as y, x, z.
        pixel_size: Grid spacing in micrometers.
        center: Object-center offset from the grid center.

    Returns:
        Coordinate arrays for x, y, and z, each shaped for broadcasting.
    """
    center_values = np.asarray([0.0, 0.0, 0.0] if center is None else center)
    center_values = (np.array(n_size) / 2) * pixel_size + center_values
    x_range = np.reshape((np.arange(1, n_size[1] + 1) * pixel_size - center_values[0]), (1, n_size[1], 1)).astype(
        np.float32
    )
    y_range = np.reshape((np.arange(1, n_size[0] + 1) * pixel_size - center_values[1]), (n_size[0], 1, 1)).astype(
        np.float32
    )
    z_range = np.reshape((np.arange(1, n_size[2] + 1) * pixel_size - center_values[2]), (1, 1, n_size[2])).astype(
        np.float32
    )
    return x_range, y_range, z_range


def create_sphere(
    n_size: Sequence[int],
    pixel_size: float,
    sphere_radius: float,
    n_sphere: complex,
    n_background: complex,
    center: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns a 3-D matrix of refractive indices for single sphere and the coordinate ranges.
    The refractive index will be n_sphere inside a sphere and n_background outside the sphere,
    with radius sphere_radius (in micrometers) and pixel_size (in micrometers).

    Args:
        n_size: Number of points in each dimension (Nx, Ny, Nz)
        pixel_size: Pixel size in micrometers
        sphere_radius: Sphere radius in micrometers
        n_sphere: Refractive index of the sphere
        n_background: Background refractive index
        center: Center of the sphere (default: [0, 0, 0])
    """

    x_range, y_range, z_range = _coordinate_ranges(n_size, pixel_size, center)

    inside = (x_range**2 + y_range**2 + z_range**2) < sphere_radius**2
    n = np.full(n_size, n_background) + inside * (n_sphere - n_background)

    return n.astype(np.complex64), x_range, y_range, z_range


def create_cylinder(
    n_size: Sequence[int],
    pixel_size: float,
    cylinder_radius: float,
    n_cylinder: complex,
    n_background: complex,
    center: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns a 3-D matrix of refractive indices for single cylinder and the coordinate ranges.
    The refractive index will be n_cylinder inside a cylinder and n_background outside the cylinder,
    with radius cylinder_radius (in micrometers) and pixel_size (in micrometers).

    Args:
        n_size: Number of points in each dimension (Nx, Ny, Nz)
        pixel_size: Pixel size in micrometers
        cylinder_radius: Cylinder radius in micrometers
        n_cylinder: Refractive index of the cylinder
        n_background: Background refractive index
        center: Center of the cylinder (default: [0, 0, 0])
    """

    x_range, y_range, z_range = _coordinate_ranges(n_size, pixel_size, center)

    inside = (x_range**2 + y_range**2) < cylinder_radius**2
    n = np.full(n_size, n_background) + inside * (n_cylinder - n_background)

    return n.astype(np.complex64), x_range, y_range, z_range


## Mie source
def create_mie_source(
    n_background: complex,
    wavelength: float,
    pixel_size: float,
    n_size: int | np.integer | Sequence[int],
    z_r: np.ndarray,
) -> np.ndarray:
    """
    Generate a linearly-polarized apodized plane wave source for Mie scattering simulation
    Args:
        n_background: Background refractive index
        wavelength: Wavelength in micrometers
        pixel_size: Pixel size in micrometers
        n_size: Number of points in each dimension (Nx, Ny, (Nz))
        z_r: z coordinates of the simulation grid (in micrometers)
    """
    # calculate source prefactor
    k = n_background * 2 * np.pi / wavelength
    prefactor = 2 * k / (1.0j * pixel_size)

    # (filter edges to reduce diffraction and the source extends into the absorbing boundaries)
    if isinstance(n_size, (int, np.integer)):
        src0 = tukey(int(n_size), 0.5)
        source_values = (prefactor * np.exp(1.0j * k * z_r[0, 0]) * src0).astype(np.complex64)
    else:
        src0 = tukey(n_size[0], 0.5).reshape((-1, 1))
        src1 = tukey(n_size[1], 0.5).reshape((1, -1))
        source_values = (prefactor * np.exp(1.0j * k * z_r[0, 0, 0]) * src0 * src1).astype(np.complex64)
    return source_values


def analytical_solution(x: Sequence[float], wavelength: float):
    """Compute analytic solution for 1D propagation in a homogeneous medium with refractive index 1

    The source is a sinc function centered at x=0

    Args:
        x: 1D array of positions to compute the solution at. Must be equally spaced and increasing
        wavelength: Wavelength
    """
    x_values = np.abs(np.asarray(x))
    h = np.abs(x_values[1] - x_values[0])  # pixel_size
    k = 2.0 * np.pi / wavelength
    phi = k * x_values

    with np.errstate(invalid="ignore"):
        u_theory = 1.0j * h / (2 * k) * np.exp(1.0j * phi) - (  # propagating plane wave
            h
            / (4 * np.pi * k)
            * (
                np.exp(1.0j * phi)
                * (
                    exp1(1.0j * (k - np.pi / h) * x_values)
                    - exp1(1.0j * (k + np.pi / h) * x_values)
                )
                - np.exp(-1.0j * phi)
                * (
                    -exp1(-1.0j * (k - np.pi / h) * x_values)
                    + exp1(-1.0j * (k + np.pi / h) * x_values)
                )
            )
        )  # diffracted wave due to the finite pixel size, which can be expressed in terms of exponential integral functions
    small = np.abs(k * x_values) < 1.0e-10  # special case for values close to 0
    u_theory[small] = 1.0j * h / (2 * k) * (1 + 2j * np.arctanh(h * k / np.pi) / np.pi)  # exact value at 0
    return u_theory


def analytical_solution_2d(x: Sequence[float], y: Sequence[float], wavelength: float):
    """Compute analytic solution for the (scalar) propagation of a plane wave in a 2D homogeneous medium.
    The source is a plane wave propagating in the +x direction. The domain is periodic in the y direction,
    so there are no diffraction effects and the solution is simply the plane wave solution.

    Args:
        x: 1D array of x-positions to compute the solution at. Must be equally spaced and increasing
        y: 1D array of y-positions to compute the solution at. Must be equally spaced and increasing
        wavelength: Wavelength in micrometers
    Returns:
        u_theory: 2D array of the same shape as (len(x), len(y)) containing the analytic solution for the
        field at each (x, y) position.
    """

    x_values = np.asarray(x)
    y_values = np.asarray(y)
    hx = np.abs(x_values[1] - x_values[0]) if len(x_values) > 1 else 1.0
    k = 2.0 * np.pi / wavelength

    u_theory = (
        1.0j
        * hx
        / (2 * k)
        * np.exp(1.0j * k * np.expand_dims(x_values, axis=1))
        * np.expand_dims(np.ones_like(y_values), axis=0)
    )  # plane wave solution (with prefactor to account for pixel size)
    small = (
        np.abs(
            k
            * np.expand_dims(x_values, axis=1)
            * np.expand_dims(np.ones_like(y_values), axis=0)
        )
        < 1.0e-10
    )  # special case for values close to 0
    u_theory[small] = 1.0j * hx / (2 * k) * (1 + 2j * np.arctanh(hx * k / np.pi) / np.pi)  # exact value at 0
    return u_theory.astype(np.complex64)


def analytical_solution_vector(
    x: Sequence[float],
    y: Sequence[float],
    wavelength: float,
    polarization: float = 1,
    z: Sequence[float] | None = None,
):
    """Analytic vector (Maxwell) plane-wave solution in freespace.

    Works for 2D (x,y) or 3D (x,y,z) grids. The plane wave propagates in +x with a chosen transverse polarization (x=0, y=1, z=2). Returns an array with last dimension size 3 for (Ex,Ey,Ez).

    Args:
        x: 1D array of x-positions (equally spaced and increasing)
        y: 1D array of y-positions (equally spaced and increasing)
        wavelength: Wavelength in micrometers
        polarization: 1 for 'y' or 2 for 'z' (transverse). 0 for 'x' allowed for completeness.
        z: Optional 1D array of z-positions. If provided returns a 4D array (nx,ny,nz,3),
           otherwise a 3D array (nx,ny,3).
    Returns:
        E_theory: complex64 array of shape (nx,ny,3) or (nx,ny,nz,3)
    """
    x_values = np.asarray(x)
    y_values = np.asarray(y)
    hx = np.abs(x_values[1] - x_values[0]) if len(x_values) > 1 else 1.0
    k = 2.0 * np.pi / wavelength

    if polarization == 1:  # y
        vec = np.array([0.0 + 0.0j, 1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex64)
    elif polarization == 2:  # z
        vec = np.array([0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex64)
    elif polarization == 0:  # x
        vec = np.array([1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex64)
    else:
        raise ValueError("polarization must be 'y', 'z', or 'x'")

    prefactor = 1.0j * hx / (2 * k)  # prefactor to account for pixel size

    if z is None:  # 2D: (nx, ny, 3)
        phase = np.exp(1.0j * k * np.expand_dims(x_values, axis=1)) * np.expand_dims(
            np.ones_like(y_values), axis=0
        )
        u_theory = (prefactor * phase)[:, :, None] * vec[None, None, :]
        small = (
            np.abs(
                k
                * np.expand_dims(x_values, axis=1)
                * np.expand_dims(np.ones_like(y_values), axis=0)
            )
            < 1.0e-10
        )  # special case for values close to 0
        if np.any(small):
            exact_val = prefactor * (1 + 2j * np.arctanh(hx * k / np.pi) / np.pi)
            u_theory[small, :] = exact_val * vec  # exact value at 0
    else:
        # 3D: (nx, ny, nz, 3). plane wave depends only on x for propagation in +x
        z_values = np.asarray(z)
        phase = (
            np.exp(1.0j * k * np.expand_dims(np.expand_dims(x_values, axis=1), axis=2))
            * np.expand_dims(np.expand_dims(np.ones_like(y_values), axis=0), axis=2)
            * np.expand_dims(np.expand_dims(np.ones_like(z_values), axis=0), axis=0)
        )
        u_theory = (prefactor * phase)[:, :, :, None] * vec[None, None, None, :]
        small = (
            np.abs(
                k
                * np.expand_dims(np.expand_dims(x_values, axis=1), axis=2)
                * np.expand_dims(np.expand_dims(np.ones_like(y_values), axis=0), axis=2)
                * np.expand_dims(np.expand_dims(np.ones_like(z_values), axis=0), axis=0)
            )
            < 1.0e-10
        )  # special case for values close to 0
        if np.any(small):
            exact_val = prefactor * (1 + 2j * np.arctanh(hx * k / np.pi) / np.pi)
            u_theory[small, :] = exact_val * vec  # exact value at 0

    return u_theory.astype(np.complex64)


def max_abs_error(e: np.ndarray, e_true: np.ndarray) -> float:
    """(Normalized) Maximum Absolute Error (MAE) ||e-e_true||_{inf} / ||e_true||

    Args:
        e: Computed field
        e_true: True field
    Returns:
        (Normalized) MAE
    """
    return float(np.max(np.abs(e - e_true)) / np.linalg.norm(e_true))


def relative_error(e: np.ndarray, e_true: np.ndarray) -> float:
    """Relative error ``⟨|e-e_true|^2⟩ / ⟨|e_true|^2⟩``

    Args:
        e: Computed field
        e_true: True field
    Returns:
        Relative Error
    """
    return float(np.nanmean(np.abs(e - e_true) ** 2) / np.nanmean(np.abs(e_true) ** 2))


def normalize(
    x: np.ndarray,
    min_val: float | None = None,
    max_val: float | None = None,
    a: float = 0,
    b: float = 1,
) -> np.ndarray:
    """Normalize x to the range [a, b]

    Args:
        x: Input array
        min_val: Minimum value (of x)
        max_val: Maximum value (of x)
        a: Lower bound for normalization
        b: Upper bound for normalization
    Returns:
        Normalized x
    """
    if min_val is None:
        min_val = float(x.min())
    if max_val is None:
        max_val = float(x.max())
    normalized_x = (x - min_val) / (max_val - min_val) * (b - a) + a
    return normalized_x


def _memoize_matscat(function: Callable[..., Any]) -> Callable[..., Any]:
    if cache is None:
        return function
    return cache.memoize(name=f"get_matscat_solution_numpy_{np.__version__}")(function)


@_memoize_matscat
def get_matscat_solution(radius, n_material, n_background, wavelength, x_r, y_r, z_r, sphere=True):
    """
    Run and get the solution from the MatScat MATLAB package (https://mathworks.com/matlabcentral/fileexchange/36831-matscat)

    Args:
        radius: Radius of the sphere or cylinder in micrometers
        n_material: Refractive index of the sphere or cylinder material
        n_background: Refractive index of the background material
        wavelength: Wavelength in micrometers
        x_r: Coordinate vector for x dimension (in micrometers)
        y_r: Coordinate vector for y dimension (in micrometers)
        z_r: Coordinate vector for z dimension (in micrometers)
        sphere: Whether the object is a sphere (True) or a cylinder (False)
    Returns:
        analytical solution for scattered field from Mie theory
    """
    _initialize_engine()
    x_r, y_r, z_r = np.meshgrid(x_r.astype(np.float64), y_r.astype(np.float64), z_r.astype(np.float64), indexing="ij")
    n_size = np.array(x_r.shape)

    if use_engine == "matlab":
        u_ref = _run_matlab_matscat(
            radius,
            n_material,
            n_background,
            wavelength,
            x_r,
            y_r,
            z_r,
            sphere,
        )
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
        eng = octave

        eng.addpath(eng.genpath("MatScat/"))
        if sphere:
            u_ref = np.array(
                eng.calcmie_nf(float(radius), float(n_material), float(n_background), float(wavelength), x_r, y_r, z_r)
            )
        else:
            u_ref = np.array(
                eng.calccyl_nf(float(radius), float(n_material), float(n_background), float(wavelength), x_r, y_r, z_r)
            )
    else:
        raise ValueError("Invalid use_engine. Should be 'matlab' or 'octave'")

    u_ref = np.moveaxis(u_ref, (0, -1), (2, 0))  # change MATLAB [y, x, z, pol] to [pol, x, y, z]
    u_ref = u_ref[(1, 0, 2), ...]  # x and y polarization are switched in MATLAB

    # for some reason is the center pixel value for the returned field is zero
    # when even number of grid points are used. we fill in center pixel with
    # the average value of direct neighbours
    if sphere:
        if n_size[0] % 2 == 0:
            for i in range(u_ref.shape[0]):
                u_ref[(i,) + tuple(n_size // 2 - 1)] = (
                    u_ref[i, n_size[0] // 2 - 1, n_size[1] // 2 - 2, n_size[2] // 2]
                    + u_ref[i, n_size[0] // 2 - 1, n_size[1] // 2, n_size[2] // 2 - 1]
                ) / 2
    else:
        for i in range(u_ref.shape[0]):
            u_ref[(i,) + tuple((n_size // 2 - 1)[:2])] = (
                u_ref[i, n_size[0] // 2, n_size[1] // 2 - 1] + u_ref[i, n_size[0] // 2 - 2, n_size[1] // 2 - 1]
            ) / 2

    return u_ref.astype(np.complex64)


def save_log(filename, log_data):
    """
    Save log data to a file
    """
    with open(f"{filename}.txt", "a") as file:
        file.write(log_data)


def results_dict(u: np.ndarray | None, iterations: int, sim_time: float):
    """
    Return a dictionary of results with keys 'u' (field), 'iterations', and 'sim_time'
    """
    return {"u": u, "iterations": iterations, "sim_time": sim_time}
