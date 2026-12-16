import json
import sys
from subprocess import CompletedProcess

from wavesim_benchmarks import benchmark_cli


def test_available_solvers_isolates_crashing_backend_import(monkeypatch, capsys) -> None:
    benchmark_cli._solver_available.cache_clear()
    calls = []
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        solver_name = command[-1]
        calls.append(solver_name)
        if solver_name == "Meep":
            return CompletedProcess(command, -11, stdout="", stderr="")
        return CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(benchmark_cli.subprocess, "run", fake_run)

    assert benchmark_cli._available_solvers(("Meep", "WaveSim")) == ["WaveSim"]
    assert benchmark_cli._available_solvers(("Meep",)) == []
    assert calls == ["Meep", "WaveSim"]
    assert json.loads(commands[0][-2]) == sys.path
    assert "Meep backend import failed in an isolated process" in capsys.readouterr().err
    benchmark_cli._solver_available.cache_clear()
