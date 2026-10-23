import os
import gc
import psutil
from multiprocessing import Process, Queue


def memory_comparison_settings():
    """Configure GPU memory measurement and return the relevant memory pools.

    Returns:
        A tuple containing available GPU memory in GiB, the CuPy memory pools,
        and the FFT plan cache.
    """
    import cupy as cp
    from torch.cuda import mem_get_info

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
    """Apply memory-comparison settings once, on first use."""
    global _settings
    if _settings is None:
        _settings = memory_comparison_settings()
    return _settings


def memory_limit_gb(use_gpu: bool) -> float:
    """Return the currently available GPU VRAM or system RAM in GiB."""
    if use_gpu:
        return _get_settings()[0]
    return psutil.virtual_memory().available / 1024**3


def __getattr__(name):
    """Expose GPU memory settings lazily so importing this module has no side effects."""
    names = ("max_memory", "mempool", "pinned_mempool", "cache")
    if name in names:
        return _get_settings()[names.index(name)]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def clear_memory(mempool, pinned_mempool):
    """Release cached CPU and GPU memory before or after a simulation.

    Args:
        mempool: CuPy device-memory pool to clear.
        pinned_mempool: CuPy pinned-host-memory pool to clear.
    """
    from torch.cuda import empty_cache, reset_peak_memory_stats

    reset_peak_memory_stats()
    mempool.free_all_blocks()
    pinned_mempool.free_all_blocks()
    gc.collect()
    empty_cache()


def get_memory_usage(solver, params):
    """Run one simulation and report its iteration, duration, and peak memory.

    CPU simulations use a child process to isolate their memory measurement.

    Args:
        solver: Solver class to instantiate.
        params: Keyword arguments passed to the solver constructor.

    Returns:
        A tuple of iteration count, simulation time, and peak memory in GiB.
    """
    if solver.__name__ == "MeepSolver":
        instance = solver(**params)
        results, peak_memory = instance.simulate_with_memory(
            max_iterations=10,
            memory_monitor=_process_tree_memory_gb,
        )
        return results["iterations"], results["sim_time"], peak_memory

    if params["use_gpu"]:
        _, mempool, pinned_mempool, _ = _get_settings()
        clear_memory(mempool, pinned_mempool)

        if solver.__name__ == "kWaveSolver":
            from pynvml import nvmlDeviceGetHandleByIndex, nvmlDeviceGetMemoryInfo, nvmlInit

            nvmlInit()
            handle = nvmlDeviceGetHandleByIndex(0)
            gpu_info = nvmlDeviceGetMemoryInfo(handle)
            used_vram_before = int(gpu_info.used) / (1024**3)  # in GB

        iterations, sim_time, peak_memory = run_iteration(solver, params)

        if solver.__name__ == "kWaveSolver":
            from pynvml import nvmlDeviceGetHandleByIndex, nvmlDeviceGetMemoryInfo, nvmlShutdown

            handle = nvmlDeviceGetHandleByIndex(0)
            gpu_info = nvmlDeviceGetMemoryInfo(handle)
            used_vram = int(gpu_info.used) / (1024**3)  # in GB
            nvmlShutdown()
            peak_memory = used_vram - used_vram_before  # in GB
        elif solver.__name__ == "MacroMaxSolver":  # PyTorch
            from torch.cuda import max_memory_allocated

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
    """Return process-tree memory in GiB, preferring PSS to avoid shared-page duplication.

    Args:
        pid: Root process ID.

    Returns:
        Total process-tree memory in GiB, or zero if the process no longer exists.
    """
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
    """Run one CPU memory measurement in a child process.

    Args:
        solver: Solver class to instantiate.
        params: Keyword arguments passed to the solver constructor.
        queue: Multiprocessing queue receiving the result tuple.
    """
    queue.put((run_iteration(solver, params)))


def run_iteration(solver, params):
    """Run one simulation and measure its process's resident memory.

    Args:
        solver: Solver class to instantiate.
        params: Keyword arguments passed to the solver constructor.

    Returns:
        A tuple of iteration count, simulation time, and resident memory in GiB.
    """
    process = psutil.Process(os.getpid())
    s = solver(**params)
    results_dict = s.simulate(max_iterations=10)
    iterations = results_dict["iterations"]
    sim_time = results_dict["sim_time"]
    peak_memory = process.memory_info().rss / (1024**3)  # in GB
    return iterations, sim_time, peak_memory
