import shutil

import pytest

pytest.importorskip("meep")

from wavesim_benchmarks import meep_solver


def test_mpi_launcher_uses_valid_mpiexec_override(monkeypatch) -> None:
    monkeypatch.setenv("MPIEXEC", "/current/env/bin/mpiexec")
    monkeypatch.setattr(shutil, "which", lambda command: command if command == "/current/env/bin/mpiexec" else None)

    assert meep_solver._find_mpi_launcher() == "/current/env/bin/mpiexec"


def test_mpi_launcher_falls_back_when_override_is_stale(monkeypatch) -> None:
    monkeypatch.setenv("MPIEXEC", "/removed/env/bin/mpirun")
    monkeypatch.setattr(
        shutil,
        "which",
        lambda command: "/current/env/bin/mpirun" if command == "mpirun" else None,
    )

    with pytest.warns(RuntimeWarning, match="falling back"):
        launcher = meep_solver._find_mpi_launcher()

    assert launcher == "/current/env/bin/mpirun"


def test_mpi_launcher_reports_when_no_launcher_is_available(monkeypatch) -> None:
    monkeypatch.setenv("MPIEXEC", "/removed/env/bin/mpirun")
    monkeypatch.setattr(shutil, "which", lambda command: None)

    with pytest.warns(RuntimeWarning, match="falling back"):
        with pytest.raises(RuntimeError, match="MPIEXEC is set"):
            meep_solver._find_mpi_launcher()
