import os
import sys
from types import ModuleType, SimpleNamespace

from wavesim_benchmarks.utilities import memory_usage


class _FakeProcess:
    def __init__(self, info, children=()):
        self.info = info
        self._children = children

    def children(self, recursive):
        assert recursive
        return self._children

    def memory_full_info(self):
        return self.info


def test_process_tree_memory_sums_pss(monkeypatch) -> None:
    child = _FakeProcess(type("MemoryInfo", (), {"pss": 200, "rss": 500})())
    root = _FakeProcess(type("MemoryInfo", (), {"pss": 100, "rss": 400})(), [child])
    monkeypatch.setattr(memory_usage.psutil, "Process", lambda pid: root)

    assert memory_usage._process_tree_memory_gb(123) == 300 / 1024**3


def test_process_tree_memory_falls_back_to_rss_without_pss(monkeypatch) -> None:
    child = _FakeProcess(type("MemoryInfo", (), {"rss": 500})())
    root = _FakeProcess(type("MemoryInfo", (), {"rss": 400})(), [child])
    monkeypatch.setattr(memory_usage.psutil, "Process", lambda pid: root)

    assert memory_usage._process_tree_memory_gb(123) == 900 / 1024**3


def test_gpu_memory_usage_samples_own_process_once(monkeypatch) -> None:
    nvml = ModuleType("pynvml")
    current_pid = os.getpid()
    state = {"used": 100, "device_used": 100}
    setattr(nvml, "NVML_VALUE_NOT_AVAILABLE_ulonglong", (1 << 64) - 1)
    setattr(
        nvml,
        "nvmlDeviceGetComputeRunningProcesses_v3",
        lambda _handle: [
            SimpleNamespace(pid=current_pid, usedGpuMemory=state["used"]),
            SimpleNamespace(pid=current_pid + 1, usedGpuMemory=10_000),
        ],
    )
    setattr(nvml, "nvmlDeviceGetHandleByIndex", lambda index: index)
    setattr(nvml, "nvmlDeviceGetMemoryInfo", lambda _handle: SimpleNamespace(used=state["device_used"]))
    setattr(nvml, "nvmlInit", lambda: None)
    setattr(nvml, "nvmlShutdown", lambda: None)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(memory_usage, "_get_settings", lambda: (1, object(), object(), object()))
    monkeypatch.setattr(memory_usage, "clear_memory", lambda *args: None)

    calls = []

    def run_iteration(solver: type, params: dict, max_iterations: int = 10):
        calls.append((solver, params))
        state["used"] = 400
        state["device_used"] = 400
        return 7, 1.5, 0

    monkeypatch.setattr(memory_usage, "run_iteration", run_iteration)

    assert memory_usage.get_memory_usage(type("Solver", (), {}), {"use_gpu": True}) == (
        7,
        1.5,
        300 / 1024**3,
    )
    assert len(calls) == 1


def test_gpu_memory_usage_falls_back_to_device_memory(monkeypatch, capsys) -> None:
    nvml = ModuleType("pynvml")
    state = {"used": 100}
    setattr(nvml, "NVML_VALUE_NOT_AVAILABLE_ulonglong", (1 << 64) - 1)
    setattr(nvml, "nvmlDeviceGetComputeRunningProcesses_v3", lambda _handle: [])
    setattr(nvml, "nvmlDeviceGetHandleByIndex", lambda index: index)
    setattr(nvml, "nvmlDeviceGetMemoryInfo", lambda _handle: SimpleNamespace(used=state["used"]))
    setattr(nvml, "nvmlInit", lambda: None)
    setattr(nvml, "nvmlShutdown", lambda: None)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(memory_usage, "_get_settings", lambda: (1, object(), object(), object()))
    monkeypatch.setattr(memory_usage, "clear_memory", lambda *args: None)

    def run_iteration(solver: type, params: dict, max_iterations: int = 10):
        state["used"] = 400
        return 3, 0.5, 0

    monkeypatch.setattr(memory_usage, "run_iteration", run_iteration)

    assert memory_usage.get_memory_usage(type("Solver", (), {}), {"use_gpu": True}) == (
        3,
        0.5,
        300 / 1024**3,
    )
    assert "device-wide readings may include other GPU activity" in capsys.readouterr().out
