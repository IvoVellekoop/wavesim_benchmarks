import sys
import numpy as np

sys.path.append('.')
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver
from wavesim_compare.utilities import analytical_solution, max_abs_error, relative_error
from examples import *

# Parameters
wavelength = 1  # wavelength in micrometer (μm)
boundary_width = 4  # boundary width in micrometer (μm)
sim_size = 20  # size of simulation domain in x direction in micrometer (μm)

source = Source(
    type = 'point_source', 
    position=[sim_size/2, 0, 0],  # source center position in the center of the domain in micrometer (μm)
)

# Loop solvers over pixel_sizes
pixel_sizes = wavelength / np.array([3, 4, 10, 20])  # pixel sizes in micrometer (μm)
for pixel_size in pixel_sizes:
    print(f'pixel size: {pixel_size:.2f}')

    # Compute the analytical solution
    c = np.arange(0, sim_size, pixel_size)
    c = c - c[int(sim_size/2/pixel_size)]
    u_ref = analytical_solution(c, wavelength)

    for solver in [WaveSimSolver, MacroMaxSolver, MeepSolver]:
        s = solver(
            medium = 'homogeneous', 
            sim_size = sim_size,
            wavelength = wavelength,
            pixel_size = pixel_size,
            boundary_width = boundary_width, 
            periodic = [False, True, True]  # for WaveSim
        )

        u, iterations, sim_time = s.simulate(source)

        # Compute maximum absolute error and relative error with respect to the analytical solution
        mae = max_abs_error(u, u_ref)
        re = relative_error(u, u_ref)

        stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; MAE {mae:.2e}; RE {re:.2e}"
        print(f"{stats}")

        # Save log
        data = f"Solver {s.name}; pixel size {pixel_size:.2f}; " + stats + "\n"
        with open('logs/log_compare_homogeneous_1D.txt', 'a') as file:
            file.write(data)
    print('-'*100)
