import shutil

import pytest


def test_meep_mpi_worker_returns_result_and_aggregate_memory() -> None:
    pytest.importorskip("meep")
    pytest.importorskip("mpi4py")
    if shutil.which("mpirun") is None and shutil.which("mpiexec") is None:
        pytest.skip("Meep MPI launcher is not available")

    from wavesim_benchmarks import MeepSolver, Source
    from wavesim_benchmarks.utilities.memory_usage import _process_tree_memory_gb

    solver = MeepSolver(
        sim_size=(1.0, 1.0),
        wavelength=1.0,
        pixel_size=0.25,
        source=Source(
            type="plane_wave",
            position=[0, 0, 0],
            shape=1.0,
            origin="topleft",
            source_plane="y",
        ),
        medium="homogeneous",
        boundary_width=0.25,
        pseudo_propagation_distance=1.0,
        periodic=[False, True, True],
    )

    from wavesim_benchmarks.parallel import MPI_RANKS

    assert solver.mpi_ranks == MPI_RANKS
    results, peak_memory = solver.simulate_with_memory(
        max_iterations=2,
        memory_monitor=_process_tree_memory_gb,
    )

    assert results["u"].shape == (4, 4)
    assert results["iterations"] > 0
    assert peak_memory > 0

    first_results = solver.simulate(max_iterations=2)
    process = solver._mpi_process
    second_results = solver.simulate(max_iterations=2)
    assert process is solver._mpi_process
    assert first_results["u"].shape == second_results["u"].shape == (4, 4)
    solver.close()
    assert solver._mpi_process is None

    worker_solver = MeepSolver(**solver._mpi_config, _mpi_worker=True)
    worker_solver.simulate(max_iterations=2)
    assert len(worker_solver.sim.dft_objects) == 1
    worker_solver.simulate(max_iterations=2)
    assert len(worker_solver.sim.dft_objects) == 1
