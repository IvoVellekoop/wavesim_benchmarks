import sys
import numpy as np

sys.path.append('.')
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver
from wavesim_compare.utilities import analytical_solution, max_abs_error, relative_error

# Parameters
wavelength = 1  # wavelength in micrometer (μm)
sim_size = 50  # size of simulation domain in x direction in micrometer (μm)
pseudo_propagation_distance = sim_size / wavelength  # pseudo-propagation distance in wavelengths

source = Source(
    type='point_source',
    position=[sim_size/2, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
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
            sim_size=sim_size,
            wavelength=wavelength,
            pixel_size=pixel_size,
            medium='homogeneous',
            source=source,
            pseudo_propagation_distance=pseudo_propagation_distance,
            use_gpu=True,  # for WaveSim and MacroMax
            periodic=[False, True, True]  # for WaveSim
        )

        sim_time_list = []
        for _ in range(5):
            u, iterations, sim_time = s.simulate()
            sim_time_list.append(sim_time)
        sim_time = np.average(sorted(sim_time_list)[:3])

        # Compute maximum absolute error and relative error with respect to the analytical solution
        mae = max_abs_error(u, u_ref)
        re = relative_error(u, u_ref)

        stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; MAE {mae:.2e}; RE {re:.2e}"
        print(f"{stats}")

        # Save log
        data = f"Solver {s.name}; pixel size {pixel_size:.2f}; " + stats + f"; Times {sim_time_list}\n"
        with open('logs/log_compare_homogeneous_1D.txt', 'a') as file:
            file.write(data)
    print('-'*100)
