"""
Memory usage comparison between WaveSim, MacroMax and Meep
==========================================================
A common script to compare the memory usage of WaveSim, MacroMax and Meep.
"""

import os
import gc
import sys
import psutil
import cupy as cp
import numpy as np
from itertools import chain, product
from multiprocessing import Process, Queue
from cupy.fft.config import get_plan_cache
from torch.cuda import empty_cache, max_memory_allocated, mem_get_info

sys.path.append(".")
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def clear_memory(mempool, pinned_mempool):
    """
    Clear CPU and GPU memory. With a debugger, for cupy code, sometimes GPU memory appears to be not fully released,
    but it does actually get freed. This can be confirmed by running the .py script, and maybe adding a time.sleep()
    at the end of this function, and checking the GPU memory usage.
    """
    mempool.free_all_blocks()
    pinned_mempool.free_all_blocks()
    gc.collect()
    empty_cache()


def run_simulation(solver, params):
    """
    Function to run a single simulation and get the peak CPU memory usage.
    """
    process = psutil.Process(os.getpid())
    s = solver(**params)
    _, iterations, sim_time = s.simulate(max_iterations=1)
    peak_memory = process.memory_info().rss / (1024**3)  # in GB
    return iterations, sim_time, peak_memory


def target(solver, params, queue):
    """
    Function for `target` argument of multiprocessing.Process(), which creates an independent process for
    run_simulation on the CPU and gives a better measure of the CPU memory used.
    """
    queue.put((run_simulation(solver, params)))


def save_log(filename, log_data):
    """
    Save log data to a file
    """
    with open(f"logs/log_compare_memory_usage_{filename}.txt", "a") as file:
        file.write(log_data)


_, max_memory = mem_get_info(device="cuda:0")
max_memory = max_memory / 1024**3  # convert bytes to GB
print(f"GPU VRAM (used as memory threshold): {max_memory:.2f} GB")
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
sim_sizes = np.arange(10, 300, 5)

skip_solver = [False] * 5
data: list = [None] * 5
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
            "boundary_width": 4 * wavelength,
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

        try:
            sim_time_list = []
            peak_memory_list = []
            for _ in range(5):
                # free (GPU) memory before a simulation run, especially needed for PyTorch after an OOM error
                clear_memory(mempool, pinned_mempool)
                if name == "Meep" or not params["use_gpu"]:
                    queue = Queue()
                    process = Process(target=target, args=(solver, params, queue))
                    process.start()
                    process.join()
                    iterations, sim_time, peak_memory = queue.get()  # Get memory from child process
                else:
                    iterations, sim_time, _ = run_simulation(solver, params)
                    if name == "MacroMax":  # PyTorch
                        peak_memory = max_memory_allocated() / 1024**3  # in GB
                    elif name == "WaveSim":  # CuPy
                        peak_memory = mempool.total_bytes() / 1024**3  # in GB
                    else:
                        peak_memory = 0.0
                sim_time_list.append(round(sim_time, 4))
                peak_memory_list.append(round(peak_memory, 4))
                clear_memory(mempool, pinned_mempool)

            peak_memory_avg = np.average(sorted(peak_memory_list)[:3])
            sim_time = np.average(sorted(sim_time_list)[:3])

            stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; peak memory {peak_memory:.2f} GB"
            print(f"{stats} ({device_used})")

            if peak_memory_avg >= max_memory:
                print(f"No OOM, but peak memory higher than max memory. {peak_memory_avg} > {max_memory}")
                raise error

            data[i] = (
                f"Solver {name} {device_used}; sim size {sim_size}; pixel size {pixel_size:.3f}; "
                + stats
                + f"; max memory {max_memory:.2f} GB; peak memory list {peak_memory_list} \n"
            )

            # Save log
            save_log(f"{name}_{device_used}", data[i])
        except error:
            print(f"sim size {sim_size} @ ppw {ppw} too large for {name} ({device_used})")
            skip_solver[i] = True
    print("-" * 100)
