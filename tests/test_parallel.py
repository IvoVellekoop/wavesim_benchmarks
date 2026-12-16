from wavesim_benchmarks.parallel import MPI_RANKS, NUM_THREADS, NUM_WORKERS


def test_thread_and_mpi_counts_share_the_common_worker_setting() -> None:
    assert NUM_WORKERS >= 1
    assert NUM_THREADS == NUM_WORKERS
    assert MPI_RANKS == NUM_WORKERS
