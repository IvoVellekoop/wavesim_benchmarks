from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import meep as mp
from mpi4py import MPI

from wavesim_benchmarks.meep_solver import MeepSolver


def main() -> None:
    """Run Meep as a one-shot worker or a persistent MPI service."""
    if len(sys.argv) == 3:
        input_path, output_path = map(Path, sys.argv[1:3])
        with input_path.open("rb") as input_file:
            solver_config, max_iterations = pickle.load(input_file)
        solver = MeepSolver(**solver_config, _mpi_worker=True)
        result = solver.simulate(max_iterations=max_iterations)
        if mp.am_master():
            with output_path.open("wb") as output_file:
                pickle.dump(result, output_file)
        return

    input_path = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    ready_path = Path(sys.argv[3])
    with input_path.open("rb") as input_file:
        solver_config = pickle.load(input_file)

    solver = MeepSolver(**solver_config, _mpi_worker=True)
    if mp.am_master():
        ready_path.touch()

    communicator = MPI.COMM_WORLD
    while True:
        command = None
        if mp.am_master():
            line = sys.stdin.readline()
            command = json.loads(line) if line else {"action": "stop"}
        command = communicator.bcast(command, root=0)
        if command["action"] == "stop":
            break

        response_path = output_dir / f"response_{command['request_id']}.pkl"
        succeeded = True
        payload = None
        try:
            payload = solver.simulate(max_iterations=command["max_iterations"])
        except Exception as exc:
            succeeded = False
            payload = f"{type(exc).__name__}: {exc}"

        if mp.am_master():
            temp_path = response_path.with_suffix(".tmp")
            with temp_path.open("wb") as output_file:
                pickle.dump((succeeded, payload), output_file)
            temp_path.replace(response_path)


if __name__ == "__main__":
    main()
