"""
Memory usage comparison between WaveSim, MacroMax and Meep
==========================================================
A common script to compare the memory usage of WaveSim, MacroMax and Meep.
"""

import gc
import sys
import cupy as cp
import numpy as np
from itertools import chain, product
from memory_profiler import memory_usage
from cupy.fft.config import get_plan_cache
from torch.cuda import empty_cache, max_memory_allocated, mem_get_info

sys.path.append(".")
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver


def clear_memory():
    """
    Clear CPU and GPU memory. With a debugger, for cupy code, sometimes GPU memory appears to be not fully released,
    but it does actually get freed. This can be confirmed by running the .py script, and maybe adding a time.sleep()
    at the end of this function, and checking the GPU memory usage.
    """
    mempool.free_all_blocks()
    pinned_mempool.free_all_blocks()
    gc.collect()
    empty_cache()


def run_simulation():
    """
    Function to run a single simulation. Needed mainly for memory profiling by memory_profiler.memory_usage().
    """
    s = solver(**params)
    u, iterations, sim_time = s.simulate(max_iterations=1)
    return s, u, iterations, sim_time


def save_log(log_data):
    """
    Save log data to a file
    """
    with open("logs/log_compare_memory_usage.txt", "a") as file:
        file.write(log_data)


_, max_mem = mem_get_info(device="cuda:0")
max_mem = max_mem / 1024**3  # convert bytes to GB
print(f"GPU VRAM (used as memory threshold): {max_mem:.2f} GB")
mempool = cp.get_default_memory_pool()
pinned_mempool = cp.get_default_pinned_memory_pool()
cache = get_plan_cache()
cache.set_size(0)  # disable the cache

# Parameters
wavelength = 1  # wavelength in micrometer (μm)
pixel_size = wavelength / 3
ppw = np.round(wavelength / pixel_size).astype(int)
print(f"points per wavelength: {ppw}")
solvers_names_errors = [
    [MacroMaxSolver, "MacroMax", RuntimeError],
    [WaveSimSolver, "WaveSim", MemoryError],
    [MeepSolver, "Meep", MemoryError],
]

# For each pixel size, loop over sim_sizes to find max possible simulation size with each solver
sim_sizes = np.arange(70, 120)

skip_solver = [True] * 5
skip_solver[2] = False
data = [None] * 5

for sim_size in sim_sizes:
    sim_size = (int(sim_size),) * 3
    print(f"\t sim_size {np.array(sim_size)}")

    source = Source(
        type="plane_wave",
        position=[1, 0, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
        shape=sim_size[1:],  # source shape in micrometer (μm)
        origin="topleft",  # source position is defined with respect to this origin
        source_plane="yz",
    )

    params_cpu = dict(
        {
            "sim_size": sim_size,
            "wavelength": wavelength,
            "pixel_size": pixel_size,
            "medium": "homogeneous",
            "source": source,
            "pseudo_propagation_distance": 0,
            "use_gpu": False,  # for WaveSim and MacroMax
            "periodic": [False, False, False],  # for WaveSim
        }
    )

    params_gpu = params_cpu.copy()
    params_gpu.update(use_gpu=True)
    runs_cpu = product([params_cpu], solvers_names_errors)
    runs_gpu = product([params_gpu], solvers_names_errors[:2])
    run_configs = list(chain(runs_gpu, runs_cpu))

    for i, params_solver_name_error in enumerate(run_configs):
        params, solver_name_error = params_solver_name_error
        solver, name, error = solver_name_error

        if name == "Meep" or not params["use_gpu"]:
            device_used = "CPU"
        else:
            device_used = "GPU"

        if skip_solver[i]:
            print(f"not running {name} {device_used} [{i}]")
            continue

        # this call is needed to free GPU memory before a simulation run, escpecially for PyTorch after an OOM error
        clear_memory()

        try:
            peak_memory_list = []
            for _ in range(10):
                if name == "Meep" or not params["use_gpu"]:
                    peak_memory, [s, u, iterations, sim_time] = memory_usage(
                        run_simulation,
                        interval=0.1,
                        timeout=None,
                        max_usage=True,
                        multiprocess=True if name == "Meep" else False,
                        retval=True,
                    )  # Peak CPU memory in MiB
                    peak_memory = peak_memory / 1024
                else:
                    s, u, iterations, sim_time = run_simulation()

                    if name == "WaveSim":
                        peak_memory = mempool.total_bytes() / 1024**3
                    elif name == "MacroMax":
                        peak_memory = max_memory_allocated() / 1024**3
                peak_memory_list.append(round(peak_memory, 4))
                del s, u
                clear_memory()

            peak_memory = np.average(sorted(peak_memory_list)[:3])

            stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; peak_memory {peak_memory:.2f} GB"
            print(f"{stats} ({device_used})")

            if peak_memory >= max_mem:
                raise error

            data[i] = (
                f"Solver {name} {device_used}; sim_size {sim_size}; pixel_size {pixel_size:.3f}; "
                + stats
                + f"; max_mem {max_mem:.2f} GB; peak_memory_list {peak_memory_list} \n"
            )

            # Save log
            save_log(data[i]) if sim_size[0] == sim_sizes[-1] else None
        except error:
            print(f"sim size {sim_size} @ ppw {ppw} too large for {name} ({device_used})")
            skip_solver[i] = True

            # Save log
            save_log(data[i]) if data[i] is not None else None

    print("-" * 100)
