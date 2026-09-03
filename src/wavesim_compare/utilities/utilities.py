import numpy as np
from typing import Sequence
from scipy.special import exp1, hankel1
from scipy.sparse.linalg import eigs
from scipy.signal.windows import tukey
from scipy.sparse import csr_matrix, eye_array
from diskcache import Cache

try:
    import matlab.engine

    use_engine = "matlab"
except ModuleNotFoundError:
    try:
        from oct2py import octave

        use_engine = "octave"
    # If both are not available, set use_engine to None, print a warning to the user, and skip the get_matscat_solution functions
    except ModuleNotFoundError:
        use_engine = None
        print("Warning: Neither MATLAB nor Octave is available. The get_matscat_solution function will not work.")

cache = Cache("cachedir")
# cache = Cache("/home/maches/compare_wavesim/cachedir")


# Translated from MATLAB Waveguide Mode Solver by Thomas Murphy
# https://mathworks.com/matlabcentral/fileexchange/12734-waveguide-mode-solver
def svmodes(wavelength: float, guess: complex, nmodes: int, dx: float, dy: float, eps: np.ndarray, field: str):
    """
    Args:
        wavelength: wavelength in micrometer (μm)
        guess: initial guess for effective indexnmodes (refractive index of the waveguide)
        nmodes: number of modes to compute (usually fundamental, and thus, = 1)
        dx: horizontal grid spacing. Assumed to be scalar
        dy: vertical grid spacing. Assumed to be scalar
        eps: permittivity profile at the input plane
        field: 'TM' mode (EX), 'TE' mode (EY), or 'scalar'
    """
    nx, ny = eps.shape

    # now we pad eps on all sides by one grid point
    eps = np.pad(eps, 1, mode="edge")

    # compute free-space wavevector
    k = 2 * np.pi / wavelength

    dx = dx * np.ones((nx + 2, 1))
    dy = dy * np.ones((1, ny + 2))

    n = np.ones((1, nx * ny), dtype=np.complex64)
    n[:] = (np.ones((nx, 1), dtype=np.complex64) @ (dy[:, 2 : ny + 2] + dy[:, 1 : ny + 1]) / 2).flatten("F")

    s = np.ones((1, nx * ny), dtype=np.complex64)
    s[:] = (np.ones((nx, 1), dtype=np.complex64) @ (dy[:, 0:ny] + dy[:, 1 : ny + 1]) / 2).flatten("F")

    e = np.ones((1, nx * ny), dtype=np.complex64)
    e[:] = ((dx[2 : nx + 2] + dx[1 : nx + 1]) / 2 @ np.ones((1, ny), dtype=np.complex64)).flatten("F")

    w = np.ones((1, nx * ny), dtype=np.complex64)
    w[:] = ((dx[0:nx] + dx[1 : nx + 1]) / 2 @ np.ones((1, ny), dtype=np.complex64)).flatten("F")

    p = np.ones((1, nx * ny), dtype=np.complex64)
    p[:] = (dx[1 : nx + 1] @ np.ones((1, ny), dtype=np.complex64)).flatten("F")

    q = np.ones((1, nx * ny), dtype=np.complex64)
    q[:] = (np.ones((nx, 1), dtype=np.complex64) @ dy[:, 1 : ny + 1]).flatten("F")

    en = np.ones((1, nx * ny), dtype=np.complex64)
    en[:] = eps[1 : nx + 1, 2 : ny + 2].flatten("F")

    es = np.ones((1, nx * ny), dtype=np.complex64)
    es[:] = eps[1 : nx + 1, 0:ny].flatten("F")

    ee = np.ones((1, nx * ny), dtype=np.complex64)
    ee[:] = eps[2 : nx + 2, 1 : ny + 1].flatten("F")

    ew = np.ones((1, nx * ny), dtype=np.complex64)
    ew[:] = eps[0:nx, 1 : ny + 1].flatten("F")

    ep = np.ones((1, nx * ny), dtype=np.complex64)
    ep[:] = eps[1 : nx + 1, 1 : ny + 1].flatten("F")

    if field.lower() == "tm":
        an = 2 / n / (n + s)
        as_ = 2 / s / (n + s)
        ae = (
            8
            * (p * (ep - ew) + 2 * w * ew)
            * ee
            / (
                (p * (ep - ee) + 2 * e * ee) * (p**2 * (ep - ew) + 4 * w**2 * ew)
                + (p * (ep - ew) + 2 * w * ew) * (p**2 * (ep - ee) + 4 * e**2 * ee)
            )
        )
        aw = (
            8
            * (p * (ep - ee) + 2 * e * ee)
            * ew
            / (
                (p * (ep - ee) + 2 * e * ee) * (p**2 * (ep - ew) + 4 * w**2 * ew)
                + (p * (ep - ew) + 2 * w * ew) * (p**2 * (ep - ee) + 4 * e**2 * ee)
            )
        )
        ap = ep * k**2 - an - as_ - (ae * ep / ee) - (aw * ep / ew)
    elif field.lower() == "te":
        an = (
            8
            * (q * (ep - es) + 2 * s * es)
            * en
            / (
                (q * (ep - en) + 2 * n * en) * (q**2 * (ep - es) + 4 * s**2 * es)
                + (q * (ep - es) + 2 * s * es) * (q**2 * (ep - en) + 4 * n**2 * en)
            )
        )
        as_ = (
            8
            * (q * (ep - en) + 2 * n * en)
            * es
            / (
                (q * (ep - en) + 2 * n * en) * (q**2 * (ep - es) + 4 * s**2 * es)
                + (q * (ep - es) + 2 * s * es) * (q**2 * (ep - en) + 4 * n**2 * en)
            )
        )
        ae = 2 / e / (e + w)
        aw = 2 / w / (e + w)
        ap = ep * k**2 - (an * ep / en) - (as_ * ep / es) - ae - aw
    elif field.lower() == "scalar":
        an = 2 / n / (n + s)
        as_ = 2 / s / (n + s)
        ae = 2 / e / (e + w)
        aw = 2 / w / (e + w)
        ap = ep * k**2 - an - as_ - ae - aw

    ii = np.zeros((nx, ny), dtype=int)
    ii[:] = np.reshape(np.arange(0, nx * ny, dtype=int), (nx, ny), order="F")

    iall = np.zeros((1, nx * ny), dtype=int)
    iall[:] = ii.flatten("F")

    in_ = np.zeros((1, nx * (ny - 1)), dtype=int)
    in_[:] = ii[0:nx, 1:ny].flatten("F")

    is_ = np.zeros((1, nx * (ny - 1)), dtype=int)
    is_[:] = ii[0:nx, 0 : (ny - 1)].flatten("F")

    ie = np.zeros((1, (nx - 1) * ny), dtype=int)
    ie[:] = ii[1:nx, 0:ny].flatten("F")

    iw = np.zeros((1, (nx - 1) * ny), dtype=int)
    iw[:] = ii[0 : (nx - 1), 0:ny].flatten("F")

    A = csr_matrix(
        (
            np.concatenate((ap[0, iall], ae[0, iw], aw[0, ie], an[0, is_], as_[0, in_]), axis=1).squeeze(),
            (
                np.concatenate((iall, iw, ie, is_, in_), axis=1).squeeze(),
                np.concatenate((iall, ie, iw, in_, is_), axis=1).squeeze(),
            ),
        )
    )

    shift = (2 * np.pi * guess / wavelength) ** 2

    # # Matlab: [V, D]= eigs(A, -B, 60, ‘SM')
    # D, V = sla.eigs(A, 60, -B, which='SM')

    # [v,d] = eigs(A,speye(size(A)),nmodes,shift,options);
    d, v = eigs(A=A, k=nmodes, M=eye_array(*A.shape, dtype=A.dtype), sigma=shift, tol=1.0e-8)

    neff = wavelength * np.sqrt(np.diag(d)) / (2 * np.pi)
    phi = np.zeros((nx, ny, nmodes), dtype=np.complex64)
    temp = np.zeros((nx, ny), dtype=np.complex64)
    for k in range(0, nmodes):
        temp[:] = np.reshape(-v[:, k] / np.max(np.abs(v[:, k])), (nx, ny), order="F")
        phi[:, :, k] = temp

    return phi, neff


## Mie sphere
def create_sphere(n_size, pixel_size, sphere_radius, n_sphere, n_background, center=None):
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

    center = [0, 0, 0] if center is None else center

    # Calculate coordinate ranges
    center = (np.array(n_size) / 2) * pixel_size + center
    x_range = np.reshape((np.arange(1, n_size[1] + 1) * pixel_size - center[0]), (1, n_size[1], 1)).astype(np.float32)
    y_range = np.reshape((np.arange(1, n_size[0] + 1) * pixel_size - center[1]), (n_size[0], 1, 1)).astype(np.float32)
    z_range = np.reshape((np.arange(1, n_size[2] + 1) * pixel_size - center[2]), (1, 1, n_size[2])).astype(np.float32)

    # Calculate refractive index
    inside = (x_range**2 + y_range**2 + z_range**2) < sphere_radius**2
    n = np.full(n_size, n_background) + inside * (n_sphere - n_background)

    return n.astype(np.complex64), x_range, y_range, z_range


def create_cylinder(n_size, pixel_size, cylinder_radius, n_cylinder, n_background, center=None):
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

    center = [0, 0, 0] if center is None else center

    # Calculate coordinate ranges
    center = (np.array(n_size) / 2) * pixel_size + center
    x_range = np.reshape((np.arange(1, n_size[1] + 1) * pixel_size - center[0]), (1, n_size[1], 1)).astype(np.float32)
    y_range = np.reshape((np.arange(1, n_size[0] + 1) * pixel_size - center[1]), (n_size[0], 1, 1)).astype(np.float32)
    z_range = np.reshape((np.arange(1, n_size[2] + 1) * pixel_size - center[2]), (1, 1, n_size[2])).astype(np.float32)

    # Calculate refractive index
    inside = (x_range**2 + y_range**2) < cylinder_radius**2
    n = np.full(n_size, n_background) + inside * (n_cylinder - n_background)

    return n.astype(np.complex64), x_range, y_range, z_range


## Mie source
def create_mie_source(n_background, wavelength, pixel_size, n_size, z_r):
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
    if isinstance(n_size, int) or isinstance(n_size, np.int64):
        src0 = tukey(n_size, 0.5)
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
    x = np.abs(np.asarray(x))
    h = np.abs(x[1] - x[0])  # pixel_size
    k = 2.0 * np.pi / wavelength
    phi = k * x

    with np.errstate(invalid="ignore"):
        u_theory = 1.0j * h / (2 * k) * np.exp(1.0j * phi) - (  # propagating plane wave
            h
            / (4 * np.pi * k)
            * (
                np.exp(1.0j * phi) * (exp1(1.0j * (k - np.pi / h) * x) - exp1(1.0j * (k + np.pi / h) * x))
                - np.exp(-1.0j * phi) * (-exp1(-1.0j * (k - np.pi / h) * x) + exp1(-1.0j * (k + np.pi / h) * x))
            )
        )  # diffracted wave due to the finite pixel size, which can be expressed in terms of exponential integral functions
    small = np.abs(k * x) < 1.0e-10  # special case for values close to 0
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

    x = np.asarray(x)
    y = np.asarray(y)
    hx = np.abs(x[1] - x[0]) if len(x) > 1 else 1.0
    k = 2.0 * np.pi / wavelength

    u_theory = (
        1.0j * hx / (2 * k) * np.exp(1.0j * k * x[:, None]) * np.ones_like(y)[None, :]
    )  # plane wave solution (with prefactor to account for pixel size)
    small = np.abs(k * x[:, None] * np.ones_like(y)[None, :]) < 1.0e-10  # special case for values close to 0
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
    x = np.asarray(x)
    y = np.asarray(y)
    hx = np.abs(x[1] - x[0]) if len(x) > 1 else 1.0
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
        phase = np.exp(1.0j * k * x[:, None]) * np.ones_like(y)[None, :]
        u_theory = (prefactor * phase)[:, :, None] * vec[None, None, :]
        small = np.abs(k * x[:, None] * np.ones_like(y)[None, :]) < 1.0e-10  # special case for values close to 0
        if np.any(small):
            exact_val = prefactor * (1 + 2j * np.arctanh(hx * k / np.pi) / np.pi)
            u_theory[small, :] = exact_val * vec  # exact value at 0
    else:
        # 3D: (nx, ny, nz, 3). plane wave depends only on x for propagation in +x
        z = np.asarray(z)
        phase = np.exp(1.0j * k * x[:, None, None]) * np.ones_like(y)[None, :, None] * np.ones_like(z)[None, None, :]
        u_theory = (prefactor * phase)[:, :, :, None] * vec[None, None, None, :]
        small = (
            np.abs(k * x[:, None, None] * np.ones_like(y)[None, :, None] * np.ones_like(z)[None, None, :]) < 1.0e-10
        )  # special case for values close to 0
        if np.any(small):
            exact_val = prefactor * (1 + 2j * np.arctanh(hx * k / np.pi) / np.pi)
            u_theory[small, :] = exact_val * vec  # exact value at 0

    return u_theory.astype(np.complex64)


def max_abs_error(e, e_true):
    """(Normalized) Maximum Absolute Error (MAE) ||e-e_true||_{inf} / ||e_true||

    Args:
        e: Computed field
        e_true: True field
    Returns:
        (Normalized) MAE
    """
    return np.max(np.abs(e - e_true)) / np.linalg.norm(e_true)


def relative_error(e, e_true):
    """Relative error ``⟨|e-e_true|^2⟩ / ⟨|e_true|^2⟩``

    Args:
        e: Computed field
        e_true: True field
    Returns:
        Relative Error
    """
    return np.nanmean(np.abs(e - e_true) ** 2) / np.nanmean(np.abs(e_true) ** 2)


def normalize(x: np.ndarray, min_val: float = None, max_val: float = None, a: float = 0, b: float = 1) -> float:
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
        min_val = x.min()
    if max_val is None:
        max_val = x.max()
    normalized_x = (x - min_val) / (max_val - min_val) * (b - a) + a
    return normalized_x


@cache.memoize()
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
    x_r, y_r, z_r = np.meshgrid(x_r.astype(np.float64), y_r.astype(np.float64), z_r.astype(np.float64), indexing="ij")
    n_size = np.array(x_r.shape)

    if use_engine == "matlab":
        eng = matlab.engine.start_matlab()
    elif use_engine == "octave":
        eng = octave
    else:
        raise ValueError("Invalid use_engine. Should be 'matlab' or 'octave'")

    eng.addpath(eng.genpath("MatScat/"))
    if sphere:
        u_ref = np.array(
            eng.calcmie_nf(float(radius), float(n_material), float(n_background), float(wavelength), x_r, y_r, z_r)
        )
    else:
        u_ref = np.array(
            eng.calccyl_nf(float(radius), float(n_material), float(n_background), float(wavelength), x_r, y_r, z_r)
        )

    if use_engine == "matlab":
        eng.quit()

    u_ref = np.moveaxis(u_ref, (0, -1), (2, 0))  # change MATLAB [y, x, z, pol] to [pol, x, y, z]
    u_ref = u_ref[(1, 0, 2), ...]  # x and y polarization are switched in MATLAB

    # for some reason is the center pixel value for the returned field is zero
    # when even number of grid points are used. we fill in center pixel with
    # the average value of direct neighbours
    if sphere:
        if n_size[0] % 2 == 0:
            for i in range(u_ref.shape[0]):
                u_ref[i, *n_size // 2 - 1] = (
                    u_ref[i, n_size[0] // 2 - 1, n_size[1] // 2 - 2, n_size[2] // 2]
                    + u_ref[i, n_size[0] // 2 - 1, n_size[1] // 2, n_size[2] // 2 - 1]
                ) / 2
    else:
        for i in range(u_ref.shape[0]):
            u_ref[i, *(n_size // 2 - 1)[:2]] = (
                u_ref[i, n_size[0] // 2, n_size[1] // 2 - 1] + u_ref[i, n_size[0] // 2 - 2, n_size[1] // 2 - 1]
            ) / 2

    return u_ref.astype(np.complex64)


def save_log(filename, log_data):
    """
    Save log data to a file
    """
    with open(f"{filename}.txt", "a") as file:
        file.write(log_data)


def results_dict(u: np.ndarray | None, iterations: int, sim_time: float, peak_memory: float | None = None):
    """
    Return a dictionary of results with keys 'u' (field), 'iterations', and 'sim_time', and if given, 'peak_memory'
    """
    return {"u": u, "iterations": iterations, "sim_time": sim_time, "peak_memory": peak_memory}
