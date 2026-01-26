"""
Plane wave in homogeneous medium
================================
A common script to simulate propagation of a plane wave in a
homogeneous medium using WaveSim, MacroMax and Meep.
"""

import sys
import numpy as np
from itertools import product
from time import sleep
import cupy as cp
from cupy.fft.config import get_plan_cache
from torch.cuda import empty_cache, memory_allocated, memory_reserved
import gc

sys.path.append(".")
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver
from examples import *

# cp.cuda.set_allocator(None)
mempool = cp.get_default_memory_pool()
pinned_mempool = cp.get_default_pinned_memory_pool()
cache = get_plan_cache()
cache.set_size(0)  # disable the cache

# Parameters
wavelength = 1  # wavelength in micrometer (μm)
medium = "homogeneous"
periodic = [False, False, False]  # for WaveSim
# solvers = [WaveSimSolver, MacroMaxSolver]#, MeepSolver]
# names = ['WaveSim', 'MacroMax']#, 'Meep']
solvers_names_errors = [
    [WaveSimSolver, "WaveSim", MemoryError],
    [MacroMaxSolver, "MacroMax", RuntimeError],
    # [MeepSolver, 'Meep', MemoryError]
]

# Loop over params dict-solver combinations over pixel_sizes
pixel_sizes = wavelength / np.array(
    [3]
)  # np.concatenate((np.arange(3,11), np.arange(12, 21, 2)))  # pixel sizes in micrometer (μm)

# For each pixel size, loop over sim_sizes to find max possible simulation size with each solver
sim_sizes = np.arange(85, 120)  # [85, 90, 100, 110, 120]

for pixel_size in pixel_sizes:
    ppw = np.round(wavelength / pixel_size).astype(int)
    print(f"points per wavelength: {ppw}")

    skip_solver = [False, False, False]
    data = []
    for sim_size in sim_sizes:
        sim_size = (sim_size,) * 3
        print(f"sim_size {np.array(sim_size)}")

        source = Source(
            type="plane_wave",
            position=[1, 0, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
            shape=sim_size[1:],  # source shape in micrometer (μm)
            origin="topleft",  # source position is defined with respect to this origin
            source_plane="yz",
        )

        params = dict(
            {
                "sim_size": sim_size,
                "wavelength": wavelength,
                "pixel_size": pixel_size,
                "medium": medium,
                "source": source,
                "pseudo_propagation_distance": 0,
                "periodic": periodic,
            }
        )

        run_configs = list(product([params], solvers_names_errors))

        for i, params_solver_name_error in enumerate(run_configs):
            params, solver_name_error = params_solver_name_error
            solver, name, error = solver_name_error
            if skip_solver[i]:
                print(f"not running {name}")
                break

            try:
                s = solver(**params)

                u, iterations, sim_time = s.simulate(max_iterations=1)

                stats = f"Time {sim_time:2.2f} s; Iterations {iterations}"
                print(f"{stats}")

                # Save log
                data.append(
                    f"Solver {name} {'CPU' if name == 'Meep' else 'GPU'}; sim_size {sim_size}; pixel size {pixel_size:.3f}; "
                    + stats
                    + f" \n"
                )
                # data = f"Solver {s.name} {'CPU' if s.name == 'Meep' else 'GPU'}; sim_size {sim_size}; pixel size {pixel_size:.3f}; " + stats + f" \n"

                del s, u  # , iterations, sim_time, stats, data
                mempool.free_all_blocks()
                pinned_mempool.free_all_blocks()
                gc.collect()
                empty_cache()

                sleep(2)
            except error:
                print(f"sim size {sim_size} @ ppw {ppw} too large for {name}")
                skip_solver[i] = True
                with open("logs/log_compare_memory_usage.txt", "a") as file:
                    file.write(data[i])

        print("-" * 100)
