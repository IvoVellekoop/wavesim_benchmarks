"""
Shared helpers for the solver comparison benchmark scripts
==========================================================
Functions for loading solvers, building benchmark configurations, running simulations, and logging results. These are used by the benchmark scripts in ``examples/``.
"""

from collections.abc import Callable, Sequence
import importlib.util
import os
from typing import Any

import numpy as np


def load_solver_infos(solver_names: Sequence[str]):
    """Load available solvers, optionally restricting the selection via the CLI."""
    from wavesim_benchmarks import import_optional_solver

    requested = os.environ.get("wavesim_benchmarks_SOLVERS")
    selected_names = solver_names
    if requested:
        selected_names = tuple(name for name in requested.split(",") if name)
        invalid_names = set(selected_names) - set(solver_names)
        if invalid_names:
            raise ValueError(f"Unsupported solver selection for this benchmark: {', '.join(sorted(invalid_names))}")

    return [solver_info for name in selected_names if (solver_info := import_optional_solver(name))[0] is not None]


def benchmark_memory_mode(default: bool = False) -> bool:
    """Read the optional memory-mode override used by the benchmark CLI."""
    value = os.environ.get("wavesim_benchmarks_MEMORY")
    if value is None:
        return default
    if value.lower() not in ("true", "false"):
        raise ValueError("wavesim_benchmarks_MEMORY must be 'true' or 'false'")
    return value.lower() == "true"


def benchmark_ppw_range(default: np.ndarray) -> np.ndarray:
    """Read an optional comma-separated points-per-wavelength selection."""
    value = os.environ.get("wavesim_benchmarks_PPWS")
    if value is None:
        return default
    try:
        values = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise ValueError("wavesim_benchmarks_PPWS must contain comma-separated integers") from error
    if not values or any(item < 1 for item in values):
        raise ValueError("Points per wavelength must be positive integers")
    return np.asarray(values)


def benchmark_repeats(default: int = 5) -> int:
    """Read an optional number of repeats for each benchmark run."""
    value = os.environ.get("wavesim_benchmarks_REPEATS")
    if value is None:
        return default
    try:
        repeats = int(value)
    except ValueError as error:
        raise ValueError("wavesim_benchmarks_REPEATS must be a positive integer") from error
    if repeats < 1:
        raise ValueError("wavesim_benchmarks_REPEATS must be a positive integer")
    return repeats


def cuda_available() -> bool:
    """Check whether both supported GPU backends can access a CUDA device."""
    if importlib.util.find_spec("pynvml") is None:
        print("GPU benchmark configurations omitted: install the 'gpu' extra.")
        return False
    try:
        import cupy
        import torch
    except ImportError as error:
        print(f"GPU benchmark configurations omitted: install the 'gpu' extra ({error}).")
        return False

    if not torch.cuda.is_available():
        print("GPU benchmark configurations omitted: no CUDA-enabled PyTorch device is available.")
        return False
    try:
        if cupy.cuda.runtime.getDeviceCount() == 0:
            print("GPU benchmark configurations omitted: no CUDA device is available to CuPy.")
            return False
        # Exercise cuBLAS too; it is loaded lazily and may be missing even
        # when the CUDA driver and device are otherwise visible.
        cupy.vdot(cupy.ones(1), cupy.ones(1)).item()
        torch.ones(1, device="cuda").sum().item()
    except (ImportError, OSError, RuntimeError) as error:
        print(f"GPU benchmark configurations omitted: CUDA runtime check failed ({error}).")
        return False
    return True


def build_run_configs(
    solver_infos: Sequence[Sequence[Any]],
    cpu_params: dict[str, Any],
    gpu_exclusions: Sequence[str],
) -> list[tuple[dict[str, Any], Sequence[Any]]]:
    """Build CPU and supported GPU configurations, applying any device selection."""
    requested_devices = tuple(
        dict.fromkeys(
            device.strip().upper()
            for device in os.environ.get("wavesim_benchmarks_DEVICES", "").split(",")
            if device.strip()
        )
    )
    invalid_devices = set(requested_devices) - {"CPU", "GPU"}
    if invalid_devices:
        raise ValueError(f"Unsupported device selection: {', '.join(sorted(invalid_devices))}; choose CPU or GPU")

    run_configs = [(cpu_params.copy(), info) for info in solver_infos]
    if requested_devices == ("CPU",):
        return run_configs

    if not cuda_available():
        if requested_devices == ("GPU",):
            raise ValueError("GPU was requested, but no usable CUDA device is available")
    else:
        gpu_params = {**cpu_params, "use_gpu": True}
        run_configs.extend((gpu_params.copy(), info) for info in solver_infos if info[1] not in gpu_exclusions)

    if requested_devices:
        run_configs = [
            (params, info) for params, info in run_configs if device_name(params, info[1]) in requested_devices
        ]
        if not run_configs:
            raise ValueError(
                f"No benchmark configurations are available for the requested device(s): {', '.join(requested_devices)}"
            )
    return run_configs


def device_name(params: dict[str, Any], solver_name: str) -> str:
    """Return the device label, accounting for CPU-only solvers."""
    return "GPU" if params.get("use_gpu", False) and solver_name not in ("Meep", "TDMS") else "CPU"


def describe_memory_limits(run_configs: Sequence[tuple[dict[str, Any], Sequence[Any]]], limits: Sequence[float]) -> str:
    """Describe each solver configuration's available-memory threshold."""
    return ", ".join(
        f"{name} {device_name(params, name)}={limit:.2f} GiB"
        for (params, (_, name, _)), limit in zip(run_configs, limits)
    )


def run_memory_benchmark(
    solver_info,
    parameter_sets: Sequence[dict[str, Any]],
    *,
    sim_size: Any,
    ppw: int,
    pixel_size: float,
    filename: str,
    max_memory: float,
    skipped: bool,
    memory_runner: Callable,
    log_writer: Callable[[str, str], None],
    repeats: int = 5,
) -> bool:
    """Measure peak memory, log results, and indicate whether to skip later runs.

    ``parameter_sets`` can contain multiple related simulations, such as an
    object and its background. Their times are summed and their peak memory is
    combined by taking the maximum for each repeat.
    """
    solver, name, expected_error = solver_info
    device = device_name(parameter_sets[0], name)
    if skipped:
        print(f"not running {name} {device}")
        return True

    try:
        times = []
        peaks = []
        iterations = 0
        for _ in range(repeats):
            run_results = [memory_runner(solver, {**params, "pixel_size": pixel_size}) for params in parameter_sets]
            iterations = run_results[0][0]
            times.append(round(sum(result[1] for result in run_results), 4))
            peaks.append(round(max(result[2] for result in run_results), 4))

        peak_memory_avg = float(np.average(sorted(peaks)[:3]))
        sim_time = float(np.average(sorted(times)[:3]))
        peak_format = ".2e" if peak_memory_avg < 0.01 else ".2f"
        stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; " f"peak memory {peak_memory_avg:{peak_format}} GiB"
        print(f"{stats} ({device})")

        if peak_memory_avg >= max_memory:
            print(f"No OOM, but peak memory higher than max memory. {peak_memory_avg} > {max_memory}")
            raise expected_error

        entry = (
            f"Solver {name} {device}; sim size {sim_size}; ppw {ppw}; pixel size {pixel_size:.3f}; "
            f"{stats}; max memory {max_memory:.2f} GiB; peak memory list {peaks}\n"
        )
        log_writer(f"{filename}_memory_{name}_{device}", entry)
        return False
    except expected_error:
        print(f"sim size {sim_size} @ ppw {ppw} too large for {name} ({device})")
        return True


def run_solver_benchmark(
    solver_class,
    params: dict[str, Any],
    pixel_size: float,
    repeats: int,
    background_params: dict[str, Any] | None = None,
) -> tuple[Any, Any, int, float, list[float]]:
    """Run repeated simulations and optionally subtract a background run.

    Returns the computed field, solver instance, iteration count, trimmed
    average simulation time, and the per-repeat time samples.
    """
    solver = solver_class(**{**params, "pixel_size": pixel_size})
    background_solver = None
    try:
        if background_params is not None:
            background_solver = solver_class(
                **{**background_params, "pixel_size": pixel_size, "filename": "background"}
            )

        times = []
        field = None
        iterations = 0
        for _ in range(repeats):
            result = solver.simulate()
            field = result["u"]
            iterations = result["iterations"]
            sim_time = result["sim_time"]
            if background_solver is not None:
                background_result = background_solver.simulate()
                field = field - background_result["u"]
                sim_time += background_result["sim_time"]
            times.append(round(sim_time, 4))

        sim_time_avg = float(np.average(sorted(times)[:3]))
        return field, solver, iterations, sim_time_avg, times
    finally:
        for instance in (solver, background_solver):
            close = getattr(instance, "close", None)
            if callable(close):
                close()


def scale_to_reference(field: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Scale a computed field by its least-squares complex coefficient."""
    field64 = np.asarray(field, dtype=np.complex128)
    reference64 = np.asarray(reference, dtype=np.complex128)
    scale = np.vdot(field64, reference64) / np.vdot(field64, field64).real
    return field64 * scale


def accuracy_log_line(
    solver_name: str,
    device: str,
    sim_size: Any,
    ppw: int,
    pixel_size: float,
    sim_time: float,
    iterations: int,
    mae: float,
    relative_error: float,
    times: Sequence[float],
) -> str:
    """Format one accuracy/timing benchmark result row."""
    stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; MAE {mae:.2e}; RE {relative_error:.2e}"
    return (
        f"Solver {solver_name} {device}; sim size {sim_size}; ppw {ppw}; pixel size {pixel_size:.3f}; "
        f"{stats}; Times {list(times)}\n"
    )
