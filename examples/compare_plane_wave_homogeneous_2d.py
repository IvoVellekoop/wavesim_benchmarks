"""
Plane wave in homogeneous medium
================================
A common script to simulate propagation of a plane wave in a 
homogeneous medium using WaveSim, MacroMax and Meep.
"""

import sys
import numpy as np

sys.path.append('.')
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver
from wavesim_compare.utilities.plotting import plot_computed

# Parameters
wavelength = 1  # wavelength in micrometer (μm)
sim_size = (10, 10)  # size of simulation domain in x direction in micrometer (μm)
pseudo_propagation_distance = 2 * max(sim_size) / wavelength  # pseudo-propagation distance in wavelengths

source = Source(
    type='plane_wave',
    position=[1, 0, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
    shape=sim_size[1],  # source shape in micrometer (μm)
    origin='topleft',  # source position is defined with respect to this origin
    source_plane='y',
)

# Loop solvers over pixel_sizes
pixel_sizes = wavelength / np.array([3, 4, 10, 20])  # pixel sizes in micrometer (μm)
for pixel_size in pixel_sizes:
    print(f'pixel size: {pixel_size:.2f}')

    for solver in [WaveSimSolver, MacroMaxSolver, MeepSolver]:
        s = solver(
            sim_size=sim_size,
            wavelength=wavelength,
            pixel_size=pixel_size,
            medium='homogeneous',
            source=source,
            pseudo_propagation_distance=pseudo_propagation_distance,
            use_gpu=True,  # for WaveSim and MacroMax
            periodic=[False, False, True]  # for WaveSim
        )

        sim_time_list = []
        for _ in range(5):
            u, iterations, sim_time = s.simulate()
            sim_time_list.append(sim_time)
        sim_time = np.average(sorted(sim_time_list)[:3])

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

        # Save log
        data = f"Solver {s.name}; pixel size {pixel_size:.2f}; " + stats + f"; Times {sim_time_list} \n"
        with open('logs/log_compare_plane_wave_homogeneous_2D.txt', 'a') as file:
            file.write(data)
    print('-'*100)
