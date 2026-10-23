import os
import gc
import psutil
import cupy as cp
from multiprocessing import Process, Queue
from pynvml import nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetMemoryInfo, nvmlShutdown
from torch.cuda import empty_cache, max_memory_allocated, mem_get_info, reset_peak_memory_stats


def memory_comparison_settings():
    """
    Get memory settings for comparison. This includes the maximum GPU memory, the default memory pool and pinned memory pool for cupy, and the plan cache for cupy FFT.
    """
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    _, max_memory = mem_get_info(device="cuda:0")
    max_memory = max_memory / 1024**3  # convert bytes to GB
    mempool = cp.get_default_memory_pool()
    pinned_mempool = cp.get_default_pinned_memory_pool()
    cache = cp.fft.config.get_plan_cache()
    cache.set_size(0)  # disable the cache
    return max_memory, mempool, pinned_mempool, cache


_settings = None


def _get_settings():
    """Applies the memory comparison settings once, on first use (not at import, since they disable the cuFFT plan cache)."""
    global _settings
    if _settings is None:
        _settings = memory_comparison_settings()
    return _settings


def __getattr__(name):
    names = ("max_memory", "mempool", "pinned_mempool", "cache")
    if name in names:
        return _get_settings()[names.index(name)]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def clear_memory(mempool, pinned_mempool):
    """
    Clear CPU and GPU memory. With a debugger, for cupy code, sometimes GPU memory appears to be not fully released,
    but it does actually get freed. This can be confirmed by running the .py script, and maybe adding a time.sleep()
    at the end of this function, and checking the GPU memory usage.
    """
    reset_peak_memory_stats()
    mempool.free_all_blocks()
    pinned_mempool.free_all_blocks()
    gc.collect()
    empty_cache()


def get_memory_usage(solver, params):
    """
    Function to run a single simulation and get the peak CPU/GPU memory usage. Creating an independent process for
    run_iteration on the CPU gives a better measure of the CPU memory used.
    """
    _, mempool, pinned_mempool, _ = _get_settings()
    if solver.__name__ == "MeepSolver":
        instance = solver(**params)
        results, peak_memory = instance.simulate_with_memory(
            max_iterations=10,
            memory_monitor=_process_tree_memory_gb,
        )
        return results["iterations"], results["sim_time"], peak_memory

    if params["use_gpu"] or solver.__name__ == "kWaveSolver":
        # free (GPU) memory before a simulation run, especially needed for PyTorch after an OOM error
        clear_memory(mempool, pinned_mempool)

        if params["use_gpu"] and solver.__name__ == "kWaveSolver":
            nvmlInit()
            handle = nvmlDeviceGetHandleByIndex(0)
            gpu_info = nvmlDeviceGetMemoryInfo(handle)
            used_vram_before = int(gpu_info.used) / (1024**3)  # in GB

        iterations, sim_time, peak_memory = run_iteration(solver, params)

        if params["use_gpu"]:
            if solver.__name__ == "kWaveSolver":
                handle = nvmlDeviceGetHandleByIndex(0)
                gpu_info = nvmlDeviceGetMemoryInfo(handle)
                used_vram = int(gpu_info.used) / (1024**3)  # in GB
                nvmlShutdown()
                peak_memory = used_vram - used_vram_before  # in GB
            elif solver.__name__ == "MacroMaxSolver":  # PyTorch
                peak_memory = max_memory_allocated() / 1024**3  # in GB
            elif solver.__name__ == "WaveSimSolver":  # CuPy
                peak_memory = mempool.total_bytes() / (1024**3)  # in GB

        clear_memory(mempool, pinned_mempool)
    else:
        queue = Queue()
        process = Process(target=target, args=(solver, params, queue))
        process.start()
        process.join()
        iterations, sim_time, peak_memory = queue.get()  # Get memory from child process
        process.close()
    return iterations, sim_time, peak_memory


def _process_tree_memory_gb(pid):
    """Return aggregate process-tree memory in GB, preferring PSS to avoid double-counting shared pages."""
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0.0

    memory_info = []
    for process in processes:
        try:
            memory_info.append(process.memory_full_info())
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue

    if not memory_info:
        return 0.0
    pss_values = [getattr(info, "pss", None) for info in memory_info]
    if all(value is not None for value in pss_values):
        total_bytes = sum(value for value in pss_values if value is not None)
    else:
        total_bytes = sum(info.rss for info in memory_info)
    return total_bytes / 1024**3


def target(solver, params, queue):
    """
    Function for `target` argument of multiprocessing.Process(), which creates an independent process for
    run_iteration on the CPU and gives a better measure of the CPU memory used.
    """
    queue.put((run_iteration(solver, params)))


def run_iteration(solver, params):
    """
    Function to run a single simulation and get the peak CPU memory usage.
    """
    process = psutil.Process(os.getpid())
    s = solver(**params)
    results_dict = s.simulate(max_iterations=10)
    iterations = results_dict["iterations"]
    sim_time = results_dict["sim_time"]
    peak_memory = process.memory_info().rss / (1024**3)  # in GB
    return iterations, sim_time, peak_memory
