from subprocess import CompletedProcess
import sys

import pytest

from examples import benchmark_utils
from wavesim_benchmarks import benchmark_cli


def _solver_infos():
    return [(object(), name, Exception) for name in ("Meep", "WaveSim")]


def test_build_run_configs_filters_requested_devices(monkeypatch) -> None:
    monkeypatch.setenv("wavesim_benchmarks_DEVICES", "CPU,GPU")
    monkeypatch.setattr(benchmark_utils, "cuda_available", lambda: True)

    configs = benchmark_utils.build_run_configs(
        _solver_infos(),
        {"use_gpu": False},
        gpu_exclusions=("Meep",),
    )

    assert [(benchmark_utils.device_name(params, info[1]), info[1]) for params, info in configs] == [
        ("CPU", "Meep"),
        ("CPU", "WaveSim"),
        ("GPU", "WaveSim"),
    ]


def test_cpu_selection_does_not_check_cuda(monkeypatch) -> None:
    monkeypatch.setenv("wavesim_benchmarks_DEVICES", "CPU")
    monkeypatch.setattr(
        benchmark_utils,
        "cuda_available",
        lambda: pytest.fail("CPU-only selection should not check CUDA"),
    )

    configs = benchmark_utils.build_run_configs(_solver_infos(), {"use_gpu": False}, gpu_exclusions=())

    assert [params["use_gpu"] for params, _ in configs] == [False, False]


def test_gpu_selection_requires_available_compatible_solver(monkeypatch) -> None:
    monkeypatch.setenv("wavesim_benchmarks_DEVICES", "GPU")
    monkeypatch.setattr(benchmark_utils, "cuda_available", lambda: True)

    with pytest.raises(ValueError, match="No benchmark configurations"):
        benchmark_utils.build_run_configs(_solver_infos()[:1], {"use_gpu": False}, gpu_exclusions=("Meep",))


def test_gpu_selection_requires_cuda(monkeypatch) -> None:
    monkeypatch.setenv("wavesim_benchmarks_DEVICES", "GPU")
    monkeypatch.setattr(benchmark_utils, "cuda_available", lambda: False)

    with pytest.raises(ValueError, match="no usable CUDA device"):
        benchmark_utils.build_run_configs(_solver_infos(), {"use_gpu": False}, gpu_exclusions=())


def test_cli_passes_selected_devices_to_benchmark(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["wavesim-benchmarks", "scalar-1d", "--device", "CPU", "--device", "GPU"])
    monkeypatch.setattr(benchmark_cli, "_available_solvers", lambda _: ["WaveSim"])
    captured = {}

    def fake_run(command, *, cwd, env, check):
        captured.update(env)
        return CompletedProcess(command, 0)

    monkeypatch.setattr(benchmark_cli.subprocess, "run", fake_run)

    assert benchmark_cli.main() == 0
    assert captured["wavesim_benchmarks_DEVICES"] == "CPU,GPU"
