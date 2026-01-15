"""
Plane wave in homogeneous medium
================================
A common script to simulate propagation of a plane wave in a 
homogeneous medium using WaveSim, MacroMax and Meep.
"""

import sys
import numpy as np
from itertools import product

sys.path.append('.')
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver
from wavesim_compare.utilities.plotting import plot_computed

# Parameters
sim_size = (10, 10)  # size of simulation domain in x direction in micrometer (μm)
wavelength = 1  # wavelength in micrometer (μm)
pseudo_propagation_distance = 2 * max(sim_size) / wavelength  # pseudo-propagation distance in wavelengths
medium = 'homogeneous'
source = Source(
    type='plane_wave',
    position=[1, 0, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
    shape=sim_size[1],  # source shape in micrometer (μm)
    origin='topleft',  # source position is defined with respect to this origin
    source_plane='y',
)
use_gpu = True  # for WaveSim and MacroMax
periodic = [False, False, True]  # for WaveSim

params = dict(
    {
        'sim_size' : sim_size,
        'wavelength' : wavelength,
        'medium' : medium,
        'source' : source,
        'pseudo_propagation_distance' : pseudo_propagation_distance,
        'use_gpu' : use_gpu,
        'periodic' : periodic,
    }
)

solvers = [WaveSimSolver, MacroMaxSolver, MeepSolver]

run_configs = list(product([params], solvers))

# Loop over params dict-solver combinations over pixel_sizes
pixel_sizes = wavelength / np.concatenate((np.arange(3,11), np.arange(12, 21, 2)))  # pixel sizes in micrometer (μm)
for pixel_size in pixel_sizes:
    print(f'points per wavelength: {wavelength / pixel_size:.0f}')

    for params, solver in run_configs:
        s = solver(
            pixel_size=pixel_size,
            **params
        )

        sim_time_list = []
        for _ in range(5):
            u, iterations, sim_time = s.simulate(
                max_iterations=mmax_iterations if s.name=='MacroMax' else None
            )
            sim_time_list.append(round(sim_time, 4))
        sim_time = np.average(sorted(sim_time_list)[:3])

        if s.name == 'WaveSim':
            mmax_iterations = iterations

        # Plot the results
        plot_computed(
            u=u,
            pixel_size=pixel_size,
            normalize_u=False,
            show=False,
            save=True,
            filename=f'logs/compare_plane_wave_homogeneous_2D_pxl{pixel_size:.2f}_{s.name}'
        )

        stats = f"Time {sim_time:2.2f} s; Iterations {iterations}"
        print(f"{stats}")

        if not params['use_gpu'] or s.name == 'Meep':
            device_used = 'CPU'
        else:
            device_used = 'GPU'

        # Save log
        data = f"Solver {s.name} {device_used}; pixel size {pixel_size:.3f}; " + stats + f"; Times {sim_time_list} \n"
        with open('logs/log_compare_plane_wave_homogeneous_2D.txt', 'a') as file:
            file.write(data)
    print('-'*100)
