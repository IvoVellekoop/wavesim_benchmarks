import pytest


def test_single_process_simulation_bypasses_mpi_worker(monkeypatch) -> None:
    pytest.importorskip("meep")

    from wavesim_benchmarks.meep_solver import MeepSolver

    solver = MeepSolver.__new__(MeepSolver)
    solver.single_process = True
    solver._mpi_worker = False
    solver.name = "Meep"
    expected_result = {"iterations": 2}

    def simulate_local(max_iterations):
        assert max_iterations == 2
        return expected_result

    def fail_persistent_worker(max_iterations):
        pytest.fail("single-process mode must not launch the persistent MPI worker")

    monkeypatch.setattr(solver, "_simulate_local", simulate_local)
    monkeypatch.setattr(solver, "_simulate_persistent_mpi", fail_persistent_worker)

    assert solver.simulate(max_iterations=2) == expected_result


def test_default_simulation_uses_mpi_worker(monkeypatch) -> None:
    pytest.importorskip("meep")

    from wavesim_benchmarks.meep_solver import MeepSolver

    solver = MeepSolver.__new__(MeepSolver)
    solver.single_process = False
    solver._mpi_worker = False
    solver.name = "Meep"
    expected_result = {"iterations": 2}

    def simulate_worker(max_iterations):
        assert max_iterations == 2
        return expected_result

    def fail_local(max_iterations):
        pytest.fail("default mode must use the persistent MPI worker")

    monkeypatch.setattr(solver, "_simulate_persistent_mpi", simulate_worker)
    monkeypatch.setattr(solver, "_simulate_local", fail_local)

    assert solver.simulate(max_iterations=2) == expected_result
