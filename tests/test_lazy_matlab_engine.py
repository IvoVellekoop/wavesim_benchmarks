from importlib.machinery import ModuleSpec
from types import SimpleNamespace


def test_engine_is_not_initialized_during_package_import() -> None:
    from wavesim_benchmarks.utilities import utilities

    assert utilities._engine_checked is False


def test_matlab_engine_is_detected_without_importing_native_module(monkeypatch) -> None:
    from wavesim_benchmarks.utilities import utilities

    discovered_modules = []

    def find_spec(name):
        discovered_modules.append(name)
        if name == "matlab.engine":
            return ModuleSpec(name, loader=None)
        return None

    monkeypatch.setattr(utilities.importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(utilities, "_engine_checked", False)
    monkeypatch.setattr(utilities, "use_engine", None)

    utilities._initialize_engine()
    utilities._initialize_engine()

    assert discovered_modules == ["matlab.engine"]
    assert utilities.use_engine == "matlab"


def test_matlab_worker_failure_is_reported_without_importing_in_parent(monkeypatch) -> None:
    from wavesim_benchmarks.utilities import utilities

    def failed_worker(*args, **kwargs):
        return SimpleNamespace(returncode=-11, stderr="", stdout="")

    monkeypatch.setattr(utilities.subprocess, "run", failed_worker)

    try:
        utilities._run_matlab_matscat(
            1.0,
            1.5,
            1.0,
            0.5,
            utilities.np.zeros((2, 2, 2)),
            utilities.np.zeros((2, 2, 2)),
            utilities.np.zeros((2, 2, 2)),
            True,
        )
    except RuntimeError as error:
        assert "MATLAB MatScat worker exited with status -11" in str(error)
    else:
        raise AssertionError("a failed MATLAB worker must be reported")
