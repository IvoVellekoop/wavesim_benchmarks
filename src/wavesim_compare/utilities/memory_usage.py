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
    max_memory = max_memory / 1024**3  # convert bytes to GiB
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
    GPU simulations use NVML to sample memory used by this process and its
    descendants, falling back to device-wide usage if process data is
    unavailable. Both report the increase above pre-simulation usage.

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
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from pynvml import (
            NVML_VALUE_NOT_AVAILABLE_ulonglong,
            nvmlDeviceGetComputeRunningProcesses_v3,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetMemoryInfo,
            nvmlInit,
            nvmlShutdown,
        )

        _, mempool, pinned_mempool, _ = _get_settings()
        clear_memory(mempool, pinned_mempool)

        def sample_process_peak(handle, stop, started, interval_s=0.005):
            root_pid = os.getpid()
            peak_process_bytes = peak_device_bytes = 0
            sampled_process_memory = False

            def sample():
                nonlocal peak_process_bytes, peak_device_bytes, sampled_process_memory
                try:
                    pids = {root_pid}
                    pids.update(child.pid for child in psutil.Process(root_pid).children(recursive=True))
                except psutil.NoSuchProcess:
                    pids = {root_pid}

                used_bytes = 0
                process_memory_available = False
                for process in nvmlDeviceGetComputeRunningProcesses_v3(handle):
                    if process.pid not in pids:
                        continue
                    used = process.usedGpuMemory
                    if used is not None and used != NVML_VALUE_NOT_AVAILABLE_ulonglong:
                        used_bytes += int(used)
                        process_memory_available = True

                if process_memory_available:
                    sampled_process_memory = True
                    peak_process_bytes = max(peak_process_bytes, used_bytes)
                device_bytes = int(nvmlDeviceGetMemoryInfo(handle).used)
                peak_device_bytes = max(peak_device_bytes, device_bytes)
                return used_bytes, device_bytes

            try:
                baseline_process_bytes, baseline_device_bytes = sample()
                started.set()
                while not stop.wait(interval_s):
                    sample()
                sample()
                if sampled_process_memory:
                    return max(peak_process_bytes - baseline_process_bytes, 0), "process"
                return max(peak_device_bytes - baseline_device_bytes, 0), "device"
            finally:
                started.set()

        nvmlInit()
        try:
            handle = nvmlDeviceGetHandleByIndex(0)
            stop = threading.Event()
            started = threading.Event()

            with ThreadPoolExecutor(max_workers=1) as executor:
                monitor = executor.submit(sample_process_peak, handle, stop, started)
                started.wait()
                if monitor.done():
                    monitor.result()
                try:
                    result = run_iteration(solver, params, max_iterations=10)
                finally:
                    stop.set()

                peak_bytes, measurement_scope = monitor.result()  # Propagates sampling errors.
        finally:
            nvmlShutdown()

        peak_memory = peak_bytes / 1024**3
        # print(f"Peak GPU memory increase: {peak_memory:.3f} GiB, {peak_memory*1024:.3f} MiB")
        # if measurement_scope == "device":
        #     print("NVML did not expose per-process usage; device-wide readings may include other GPU activity.")

        clear_memory(mempool, pinned_mempool)
        iterations, sim_time, _ = result
        return iterations, sim_time, peak_memory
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


def run_iteration(solver, params, max_iterations=10):
    """Run one simulation and measure its process's resident memory.

    Args:
        solver: Solver class to instantiate.
        params: Keyword arguments passed to the solver constructor.

    Returns:
        A tuple of iteration count, simulation time, and resident memory in GiB.
    """
    process = psutil.Process(os.getpid())
    s = solver(**params)
    results_dict = s.simulate(max_iterations=max_iterations)
    iterations = results_dict["iterations"]
    sim_time = results_dict["sim_time"]
    peak_memory = process.memory_info().rss / (1024**3)  # in GiB
    return iterations, sim_time, peak_memory
