import sys
import numpy as np
from time import time
import matplotlib.pyplot as plt
from typing import Callable, Optional, Sequence
from wavesim.utilities import create_source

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
        max_iterations: int, maximum number of iterations. Default is 100000.
        threshold: float, tolerance for convergence. Default is 1.0e-6.
        crop_boundaries: bool, if True, crop the boundaries of the field to remove the absorbing boundaries. Default is True.
        callback: Optional[Callable], callback function that is called after each iteration.
    Returns:
        u: np.ndarray, the field in the simulation domain
        iterations: int, number of iterations taken to converge
        sim_time: float, simulation time in seconds (s)
    """
    print(f'Running solver: {solver}')
    if solver == 'wavesim' or solver == 'macromax':
        if isinstance(sources[0], str):
            if sources[0] == 'point_source':
                source_values, source_position = create_source.point_source(
                    position=sources[1],
                    pixel_size=pixel_size
                )
            elif sources[0] == 'plane_wave':
                # Create a plane wave source with incident angles theta and phi
                source_values, source_position = create_source.plane_wave(
                    shape=(sources[1]),  # source shape in micrometer (μm)
                    origin='topleft',  # source position is defined with respect to this origin
                    position=[0, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
                    source_plane='y',  # The string is always sorted by alphabetical order, so 'xz' and 'zx' are both recognized as 'xz'.
                    pixel_size=pixel_size,
                    amplitude=1,
                    # theta=np.pi / 4,  # angle of incidence of the source with respect to the source axis in radians
                    # phi=np.pi / 6,  # angle of incidence of the source in the plane orthogonal to the source axis in radians
                    wavelength=wavelength,  # wavelength must be defined for angled source, i.e. when theta or phi is not None
                )

    if solver=='wavesim':
        from wavesim.simulate import simulate
        u, iterations, residual_norm, sim_time = simulate(
            permittivity=permittivity, 
            sources=[ (source_values, source_position) ], 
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

        # # Check if problem is scalar or vector (3 or 4 elements in source position tuple, respectively)
        # if any(len(s[1])==4 for s in sources):  # sources[i][0] is the source data and sources[i][1] is the source position
        #     vectorial = True  # Solve time-harmonic Maxwell's equations for non-magnetic and non-birefringent materials
        #     # Add polarization dimension to the following variables 
        #     roi = (slice(None),) + roi
        #     top_left = [0] + top_left
        #     shape = (3,) + shape
        # else:
        #     vectorial = False  # Solve the Helmholtz equation
        # data = [s[0] for s in sources]
        # positions = [np.asarray(s[1]) + np.asarray(top_left) for s in sources]
        # source = SparseArray(data, at=positions, shape=shape).gather().squeeze()

        # Check if problem is scalar or vector (3 or 4 elements in source position tuple, respectively)
        if len(source_position)==4:
            vectorial = True  # Solve time-harmonic Maxwell's equations for non-magnetic and non-birefringent materials
            # Add polarization dimension to the following variables 
            roi = (slice(None),) + roi
            top_left = [0] + top_left
            shape = (3,) + shape
        else:
            vectorial = False  # Solve the Helmholtz equation
        positions = [np.asarray(source_position) + np.asarray(top_left)]
        source = SparseArray([source_values], at=positions, shape=shape).gather().squeeze()

        # input permittivity as np.ndarray and squeezed into macromax
        permittivity = permittivity.gather().squeeze()

        # Grid
        grid_shape = permittivity.shape
        grid = macromax.Grid(shape=grid_shape, step=pixel_size)

        # absorbing boundary
        bound = macromax.bound.LinearBound(grid, thickness=boundary_width)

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
            cell_size = mp.Vector3(*(cs + 2 * boundary_width for cs in size_um), 0)
            cell_size_nonpml = mp.Vector3(*size_um, 0)
        elif dimensions == 3:
            cell_size = mp.Vector3(([cs + 2 * boundary_width for cs in size_um]))
            cell_size_nonpml = mp.Vector3(*size_um)


        if isinstance(sources[0], str):
            if sources[0] == 'point_source':
                # Point source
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
                        center=mp.Vector3(size_um/2 - sources[1]),
                    )
                ]
            elif sources[0] == 'plane_wave':
                # Plane wave source in y axis
                sources = [
                    mp.Source(
                        mp.ContinuousSource(frequency=1 / wavelength, is_integrated=True), 
                        center=mp.Vector3(-size_um[1]/2),
                        size=mp.Vector3(y=sources[1] + 2 * boundary_width), 
                        component=mp.Ex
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
            geometry=[] if permittivity.all()==1.0+0j else None,  # replace <None> with <geometry>
            sources=sources,
            dimensions=dimensions,
            boundary_layers=boundary_layers,
            **kwargs
        )

        # Take the Fourier transform of Ex using add_dft_fields
        dft_obj = sim.add_dft_fields([mp.Ex], 1 / wavelength, 0, 1, where=nonpml_vol)

        start = time()
        # sim.run(until=30)
        # sim.run(until=mp.stop_when_dft_decayed(tol=threshold))
        sim.run(until_after_sources=100)  # Default 100 in example https://meep.readthedocs.io/en/stable/Python_Tutorials/Frequency_Domain_Solver/

        # sim.init_sim()
        # sim.solve_cw(tol=threshold, maxiters=max_iterations)
        sim_time = time() - start

        # Get the electric field data

        # # frequency-domain solver
        # u = sim.get_array(vol=nonpml_vol, component=mp.Ex)
        # # The numerical solution needs the following tweaks to somewhat match the analytic solution
        # # 1. Removing two indices (e_solution is always two indices longer for some reason),
        # # in the middle (don't understand why this is needed, but there is a dip around the middle),
        # # which are different for the real and imaginary part (as below)
        # mid = u.shape[0]//2
        # e_real = u.real
        # e_imag = u.imag
        # e_real = np.delete(e_real, [mid - 1, mid])
        # e_imag = np.delete(e_imag, [mid, mid + 1])
        # u = e_real + e_imag*1j

        # time-domain solver and then dft to get frequency-domain field
        u = sim.get_dft_array(dft_obj, mp.Ex, 0)
        # The numerical solution needs the following tweaks to somewhat match the analytic solution
        roi = tuple(slice(1, -1) for _ in range(dimensions))
        u = u[*roi]

        # The factor below gives the best match with the analytical solution
        # u *= (-1j * 1e-2 * 0.78)
        # convert to resolution dependent factor
        u *= (-1j * 1e-1 * 1.56 / resolution)

        iterations = sim.timestep()

    return u, iterations, sim_time
