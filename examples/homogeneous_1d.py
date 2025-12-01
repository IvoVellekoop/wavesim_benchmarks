import sys
import numpy as np
from wavesim.utilities.create_source import point_source

sys.path.append('.')
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver
from wavesim_compare.utilities import analytical_solution, relative_error
from wavesim_compare.utilities.plotting import plot_computed_and_reference


# wavesim =  WaveSimSolver()
# macromax = MacroMaxSolver()
# meep = MeepSolver()

# Parameters
wavelength = 1  # wavelength in micrometer (μm)
pixel_size = wavelength / 10  # pixel size in micrometer (μm)
boundary_width = 10  # boundary width in micrometer (μm)

# Medium/Structure/Permittivity
sim_size = 20  # size of simulation domain in x direction in micrometer (μm)

# Compute the analytical solution
c = np.arange(0, sim_size, pixel_size)
c = c - c[int(sim_size/2/pixel_size)]
u_ref = analytical_solution(c, wavelength)

for solver in [WaveSimSolver, MacroMaxSolver, MeepSolver]:
    s = solver(
        medium = 'free_space', 
        sim_size = sim_size,
        wavelength = wavelength,
        pixel_size = pixel_size,
        boundary_width = boundary_width, 
        periodic = [False, True, True]
    )
    # try:
    #     print(s.permittivity.shape)
    # except AttributeError:
    #     print(s.geometry)

    s.source(
        type = 'point_source', 
        shape = None,
        position=[sim_size/2, 0, 0],  # source center position in the center of the domain in micrometer (μm)
    )
    # try:
    #     print(s.source_values, s.source_position)
    # except AttributeError:
    #     print(s.sources)

    u, iterations, sim_time = s.simulate()
    print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")

    # Compute relative error with respect to the analytical solution
    re = relative_error(u, u_ref)
    print(f"Relative error with reference: {re:.2e}")

    # Plot the results
    plot_computed_and_reference(u, u_ref, pixel_size, re)

    threshold = 1.0e-3
    assert re < threshold, f"Relative error higher than {threshold}"

    print('-'*50)


# for solver in [wavesim, macromax, meep]:
    # solver.simulate(
    #     medium = 'free_space',
    #     # refractive_index = 1.0 + 0j,
    #     # source = 'point_source',
    #     # source_position
    # )
