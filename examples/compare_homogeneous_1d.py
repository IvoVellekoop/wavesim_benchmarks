import sys
import numpy as np

sys.path.append('.')
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver
from wavesim_compare.utilities import analytical_solution, max_abs_error, relative_error
from wavesim_compare.utilities.plotting import plot_computed_and_reference


# Parameters
wavelength = 1  # wavelength in micrometer (μm)
boundary_width = 10  # boundary width in micrometer (μm)

# Medium/Structure/Permittivity
sim_size = 20  # size of simulation domain in x direction in micrometer (μm)

# pixel_size = wavelength / 10  # pixel size in micrometer (μm)
pixel_sizes = wavelength / np.array([3, 4])  # , 10, 20

# Loop over pixel_sizes
for pixel_size in pixel_sizes:
    # Compute the analytical solution
    c = np.arange(0, sim_size, pixel_size)
    c = c - c[int(sim_size/2/pixel_size)]
    u_ref = analytical_solution(c, wavelength)

    # source input can be given here. for each pixel size. i.e. 
    # initialize source class here

    source = Source(
        type = 'point_source', 
        position=[sim_size/2, 0, 0],  # source center position in the center of the domain in micrometer (μm)
        shape = None,
    )

    # then give the source object to simulate, and that is where it 
    # will call a set_source() function in the source class, and the 
    # source will be created based on each solver? How to do that??

    for solver in [WaveSimSolver]:#, MacroMaxSolver, MeepSolver]:
        s = solver(
            medium = 'free_space', 
            sim_size = sim_size,
            wavelength = wavelength,
            pixel_size = pixel_size,
            boundary_width = boundary_width, 
            periodic = [False, True, True]  # for WaveSim
        )

        # s.source(
        #     type = 'point_source', 
        #     position=[sim_size/2, 0, 0],  # source center position in the center of the domain in micrometer (μm)
        #     shape = None,
        # )

        u, iterations, sim_time = s.simulate(source)

        stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s"
        print(stats)

        # Compute maximum absolute error and relative error with respect to the analytical solution
        mae = max_abs_error(u, u_ref)
        re = relative_error(u, u_ref)
        # print(f"Maximum absolute error with reference: {mae:.2e}")
        # print(f"Relative error with reference: {re:.2e}")

        # Save log
        data = f"Solver {s.name}; pixel size {s.pixel_size:.2f}; MAE {mae:.2e}; RE {re:.2e}; " + stats + "\n"
        with open('logs/log_compare_homogeneous_1D.txt', 'a') as file:
            file.write(data)

        # # Plot the results
        # plot_computed_and_reference(u, u_ref, pixel_size, re)

        # print('-'*50)
