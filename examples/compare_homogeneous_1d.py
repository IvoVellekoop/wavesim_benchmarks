import sys
import numpy as np
from itertools import chain, product

sys.path.append(".")
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver
from wavesim_compare.utilities import analytical_solution, max_abs_error, relative_error
from examples import *

# Parameters
sim_size = 50  # size of simulation domain in x direction in micrometer (μm)
wavelength = 1  # wavelength in micrometer (μm)
pseudo_propagation_distance = sim_size / wavelength  # pseudo-propagation distance in wavelengths
medium = "homogeneous"
source = Source(
    type="point_source",
    position=[sim_size / 2, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
)
use_gpu = False  # for WaveSim and MacroMax
periodic = [False, True, True]  # for WaveSim

params_cpu = dict(
    {
        "sim_size": sim_size,
        "wavelength": wavelength,
        "medium": medium,
        "source": source,
        "pseudo_propagation_distance": pseudo_propagation_distance,
        "use_gpu": use_gpu,
        "periodic": periodic,
    }
)

params_gpu = params_cpu.copy()
params_gpu.update(use_gpu=True)

solvers = [WaveSimSolver, MacroMaxSolver, MeepSolver]

runs_cpu = product([params_cpu], solvers)
runs_gpu = product([params_gpu], solvers[:2])
run_configs = list(chain(runs_cpu, runs_gpu))

# Loop over params dict-solver combinations over pixel_sizes
pixel_sizes = wavelength / np.concatenate((np.arange(3, 11), np.arange(12, 21, 2)))  # pixel sizes in micrometer (μm)
for pixel_size in pixel_sizes:
    print(f"points per wavelength: {wavelength / pixel_size:.0f}")

    # Compute the analytical solution
    c = np.arange(0, sim_size, pixel_size)
    c = c - c[int(sim_size / 2 / pixel_size)]
    u_ref = analytical_solution(c, wavelength)

    for params, solver in run_configs:
        s = solver(pixel_size=pixel_size, **params)

        sim_time_list = []
        for _ in range(8):
            u, iterations, sim_time = s.simulate()
            sim_time_list.append(round(sim_time, 4))
        sim_time = np.average(sorted(sim_time_list)[:3])

        if s.name == "Meep":
            # Normalize u to minimize ||s.u - u_ref||^2
            # Optimal scaling factor: s = <u, u_ref> / <u, u>
            scale_factor = np.dot(u.conj().flat, u_ref.flat) / np.dot(u.conj().flat, u.flat)
            u = u * scale_factor

        # Compute maximum absolute error and relative error with respect to the analytical solution
        mae = max_abs_error(u, u_ref)
        re = relative_error(u, u_ref)

        stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; MAE {mae:.2e}; RE {re:.2e}"
        print(f"{stats}")

        if not params["use_gpu"] or s.name == "Meep":
            device_used = "CPU"
        else:
            device_used = "GPU"

        # Save log
        data = f"Solver {s.name} {device_used}; pixel size {pixel_size:.3f}; " + stats + f"; Times {sim_time_list}\n"
        with open("logs/log_compare_homogeneous_1D.txt", "a") as file:
            file.write(data)
    print("-" * 100)
