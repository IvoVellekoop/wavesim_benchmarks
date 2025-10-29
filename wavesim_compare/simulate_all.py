import sys
import numpy as np
from time import time
from typing import Callable, Optional, Sequence

sys.path.append('.')

from wavesim.engine import CupyArray, NumpyArray, SparseArray
from wavesim.engine.functions import pad

def simulate_all(
    solver: str,
    permittivity: np.ndarray | NumpyArray,
    sources: Sequence[tuple[np.ndarray, Sequence[int]]],
    wavelength: float,
    pixel_size: float,
    boundary_width: float = 1.,
    max_iterations: int = 100000,
    threshold: float = 1.0e-6,
    crop_boundaries: bool = True,
    callback: Optional[Callable] = None,
    **kwargs,
):
    """Simulate the Helmholtz equation or time-harmonic Maxwell's equations for non-magnetic and non-birefringent materials in 3D 
    with a given permittivity grid and source(s). This is an advanced version of the simulate function for defining custom sources.
    Args:
        solver: str. Choose one solver from 'wavesim', 'macromax', 'meep', or 'custom'.
        permittivity: np.ndarray, the permittivity grid. Must be a 3D array of complex numbers.
        sources: list of sources. Each source is a tuple of (array of complex numbers containing source values, position).
            array of complex numbers: the source data. Must be a 3D array of complex numbers, and smaller than or equal to permittivity.shape.
            position: a tuple of 3 or 4 integers, the position of the source in pixels. 
                3 integers for solving the Helmholtz equation (scalar).
                4 integers (polarization axis, x, y, z) for solving time-harmonic Maxwell's equations for non-magnetic and non-birefringent materials (vector).
        wavelength: float, wavelength in micrometer (μm).
        pixel_size: float, pixel size in micrometer (μm) (the same for x, y, and z dimensions). Pixel size must be < wavelength/2, but we recommend using a pixel size of wavelength/4.
        boundary_width: float, boundary width in micrometer (μm). Default is 1.0 μm.
        periodic: tuple[bool, bool, bool], periodicity in each direction. Default is (False, False, False).
            This means that the simulation domain is not periodic in any direction and a wrapping correction is performed in each direction.
            If True in a direction, the simulation domain is periodic in that direction and no wrapping correction is performed.
        use_gpu: bool, if True, use CupyArray for GPU acceleration, else NumpyArray. Default is True.
        n_domains: tuple[int, int, int], number of domains in each direction (None for single domain). Default is None.
        max_iterations: int, maximum number of iterations. Default is 100000.
        threshold: float, tolerance for convergence. Default is 1.0e-6.
        alpha: float, relaxation factor for the preconditioned Richardson method. Default is 0.75.
        full_residuals: bool, if True, return full residuals, and if False, return only the final residual norm. Default is False.
        crop_boundaries: bool, if True, crop the boundaries of the field to remove the absorbing boundaries. Default is True.
        callback: Optional[Callable], callback function that is called after each iteration.
    Returns:
        u: np.ndarray, the field in the simulation domain
        iterations: int, number of iterations taken to converge
        residual_norm: float, norm of the residual at convergence
    """
    print(f'Running solver: {solver}')
    if solver=='wavesim':
        from wavesim.simulate import simulate
        u, iterations, residual_norm, sim_time = simulate(
            permittivity=permittivity, 
            sources=sources, 
            wavelength=wavelength, 
            pixel_size=pixel_size, 
            boundary_width=boundary_width,  # Boundary width in micrometer (μm)
            max_iterations=max_iterations,
            threshold=threshold,
            crop_boundaries=crop_boundaries,
            callback=callback,
            **kwargs
        )
    elif solver=='macromax':
        import macromax
        from macromax import log

        # convert from micrometer (μm) to meter (m)
        wavelength *= 1.e-6
        pixel_size *= 1.e-6
        boundary_width *= 1.e-6 

        boundary_width_voxels = int(boundary_width / pixel_size)  # Boundary width in voxels

        # Pad the permittivity array (repeating the values at the edges) and get roi for cropping
        ndim = permittivity.ndim
        if np.isscalar(boundary_width_voxels):
            boundary_widths = np.full((ndim, 2), boundary_width_voxels)
        else:
            boundary_widths = np.asarray(boundary_width_voxels)
            if boundary_widths.shape != (ndim, 2) and boundary_widths.shape != (ndim,):
                raise ValueError(
                    "The number of boundary widths must match the number of dimensions of the permittivity array"
                )
            if boundary_widths.shape == (ndim,):
                boundary_widths = np.repeat(boundary_widths[...,None], 2, axis=1)
        boundary_widths[[s==1 for s in permittivity.shape], :] = 0
        permittivity = pad(NumpyArray(permittivity), boundary_widths, mode="edge", block_array=False)
        roi = tuple(slice(bw[0], -bw[1] if bw[1] > 0 else None) for bw in boundary_widths)

        # Set up the source array
        top_left = [s.start for s in roi]
        shape = permittivity.shape

        # Check if problem is scalar or vector (3 or 4 elements in source position tuple, respectively)
        if any(len(s[1])==4 for s in sources):  # sources[i][0] is the source data and sources[i][1] is the source position
            vectorial = True  # Solve time-harmonic Maxwell's equations for non-magnetic and non-birefringent materials
            # Add polarization dimension to the following variables 
            roi = (slice(None),) + roi
            top_left = [0] + top_left
            shape = (3,) + shape
        else:
            vectorial = False  # Solve the Helmholtz equation
        data = [s[0] for s in sources]
        positions = [np.asarray(s[1]) + np.asarray(top_left) for s in sources]
        source = SparseArray(data, at=positions, shape=shape).gather().squeeze()

        # input permittivity as np.ndarray and squeezed into macromax
        permittivity = permittivity.gather().squeeze()

        # Grid
        grid_shape = permittivity.shape
        grid = macromax.Grid(shape=grid_shape, step=pixel_size)

        # absorbing boundary
        bound = macromax.bound.LinearBound(grid, thickness=boundary_width, max_extinction_coefficient=0.25)

        start = time()
        solution = macromax.solve(
            grid,
            vectorial=vectorial,
            vacuum_wavelength=wavelength,
            source_distribution=source, 
            epsilon=permittivity, 
            bound=bound, 
            dtype=np.complex64, 
            callback=lambda s: s.residue > threshold and s.iteration < max_iterations,
            **kwargs
        )
        sim_time = time() - start
        # crop the field
        if crop_boundaries:
            ndim = permittivity.ndim
            u = np.squeeze(solution.E[0, *roi[:ndim]])

        u = u * 1e12  # Scale to Volt·micrometer^{-1} (V·μm^{-1})

        iterations = solution.iteration
        residual_norm = solution.residue
    elif solver=='meep':
        import meep as mp

        resolution = wavelength / pixel_size

        permittivity = permittivity.squeeze()
        shape = np.asarray(permittivity.shape)
        dimensions = permittivity.ndim

        size_um = shape / resolution

        if dimensions == 1:
            # In Meep, a 1d cell is defined along the z direction 
            # (https://meep.readthedocs.io/en/latest/Python_Tutorials/Basics/#angular-reflectance-spectrum-of-a-planar-interface)
            cell_size = mp.Vector3(0, 0, size_um[0] + 2 * boundary_width)
            cell_size_nonpml = mp.Vector3(0, 0, size_um[0])
        elif dimensions == 2:
            cell_size = mp.vector3(*([cs + 2 * boundary_width for cs in size_um]), 0)
            cell_size_nonpml = mp.Vector3(*size_um, 0)
        elif dimensions == 3:
            cell_size = mp.vector3(([cs + 2 * boundary_width for cs in size_um]))
            cell_size_nonpml = mp.Vector3(*size_um)

        # # frequency-domain solver
        # sources = [
        #     mp.Source(
        #         mp.ContinuousSource(frequency=1 / wavelength),  # frequency in 1/μm
        #         component=mp.Ex,  # electric field component
        #         center=mp.Vector3(),
        #     )
        # ]

        # time-domain solver
        sources = [
            mp.Source(
                mp.GaussianSource(frequency=1 / wavelength, width=1),  # frequency in  micrometer^{-1} (μm^{-1})
                component=mp.Ex,  # electric field component
                center=mp.Vector3(),
            )
        ]

        boundary_layers = [mp.PML(boundary_width)]  # Thickness of PML in micrometer (μm)

        nonpml_vol = mp.Volume(
            center=mp.Vector3(),
            size=cell_size_nonpml
        )

        sim = mp.Simulation(
            cell_size=cell_size,
            resolution=resolution,
            geometry=[] if dimensions==1 else None,  # replace <None> with <geometry>
            sources=sources,
            dimensions=dimensions,
            boundary_layers=boundary_layers,
            **kwargs
        )

        # Take the Fourier transform of Ex using add_dft_fields
        dft_obj = sim.add_dft_fields([mp.Ex], 1 / wavelength, 0, 1, where=nonpml_vol)

        start = time()
        # sim.run(until=mp.stop_when_dft_decayed(tol=threshold))
        sim.run(until_after_sources=100)  # Default 100 in example https://meep.readthedocs.io/en/stable/Python_Tutorials/Frequency_Domain_Solver/

        # sim.init_sim()
        # sim.solve_cw(tol=threshold, maxiters=max_iterations)
        sim_time = time() - start

        # Get the electric field data

        # # frequency-domain solver
        # u = sim.get_array(vol=nonpml_vol, component=mp.Ex)
        # # The numerical solution needs the following tweaks to somewhat match the analytic solution
        # # 1. Removing two indics (e_solution is always two indices longer for some reason),
        # # in the middle (don't understand why this is needed, but there is a dip around the middle),
        # # which are differe for the real and imaginary part (as below)
        # mid = u.shape[0]//2
        # e_real = u.real
        # e_imag = u.imag
        # e_real = np.delete(e_real, [mid - 1, mid])
        # e_imag = np.delete(e_imag, [mid, mid + 1])
        # u = e_real + e_imag*1j

        # time-domain solver and then dft to get frequency-domain field
        u = sim.get_dft_array(dft_obj, mp.Ex, 0)
        # The numerical solution needs the following tweaks to somewhat match the analytic solution
        u = u[1:-1]

        # The factor below gives the best match with the analytical solution
        # u *= (-1j * 1e-2 * 0.78)
        # convert to resolution dependent factor
        u *= (-1j * 1e-1 * 1.56 / resolution)

        iterations = sim.timestep()

    return u, iterations, sim_time
