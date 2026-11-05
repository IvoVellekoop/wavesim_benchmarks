"""Meep worker for the side-by-side GUI. Start it with ``mpirun -n 6 python meep_worker.py``.

Reads one JSON line of parameters per solve from stdin (rank 0), solves with MeepSolver on all ranks,
saves the field to a .npy file and prints ``DONE <seconds> <path>`` on stdout.
"""

import json
import sys
import tempfile
from timeit import default_timer

import numpy as np
import meep as mp
from mpi4py import MPI

import wavesim_compare  # noqa: F401  (sets up the package before the solver imports)
from wavesim_compare.meep_solver import MeepSolver
from wavesim_compare.source import Source

def grid_size(p: dict) -> int:
    return int(round(p["size"] / p["pixel_size"]))


def permittivity(p: dict) -> np.ndarray:
    n = grid_size(p)
    px = p["pixel_size"]
    xs = (np.arange(n) + 0.5) * px
    # xs = np.arange(p["size"] + 0.1)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    eps = np.full((n, n), p["n_bg"] ** 2, dtype=np.complex64)
    sphere_eps = (p["n_sphere"] + 1j * p["sphere_loss"]) ** 2
    for cx, cy in p["circles"]:
        eps[((gx - cx) ** 2 + (gy - cy) ** 2 <= p["radius"] ** 2)] = sphere_eps
    return eps


def solve(p: dict) -> np.ndarray:
    wl = p["wavelength"]  # MeepSolver expects lengths in units of the wavelength (resolution = wavelength / pixel_size)
    px = p["pixel_size"]
    n = grid_size(p)
    size = n * px
    sx, sy = p["source_position"]
    print(f"Solving with Meep: n={n}, wl={wl}, px={px}, source_position=({sx},{sy})", flush=True)
    solver = MeepSolver(
        sim_size=(size,) * 2,
        wavelength=1.0,
        pixel_size=px,
        source=Source(type="point_source", position=[size - sx, size - sy, 0.0]),  # MeepSolver mirrors the position
        medium="custom",
        refractive_index_medium1=p["n_bg"],
        refractive_index_medium2=p["n_sphere"] + 1j * p["sphere_loss"],
        permittivity=permittivity(p),
        pseudo_propagation_distance=p["ppd"],
        # pseudo_propagation_distance=0.2 * np.sqrt(2) * n * px / wl,  # twice the domain diagonal, in wavelengths
        periodic=(False, False, True),
        component=mp.Ez,  # the scalar Helmholtz equation corresponds to the TM polarization
    )
    return solver


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    out_dir = tempfile.mkdtemp(prefix="meep_gui_") if rank == 0 else None
    out_dir = comm.bcast(out_dir, root=0)
    count = 0
    while True:
        line = sys.stdin.readline() if rank == 0 else None
        line = comm.bcast(line, root=0)
        if not line:
            break
        params = json.loads(line)
        start = default_timer()
        result = solve(params).simulate()
        elapsed = default_timer() - start
        if rank == 0:
            path = f"{out_dir}/field_{count % 2}.npy"
            np.save(path, np.asarray(result["u"]).squeeze())
            print(f"DONE {elapsed:.4f} {path}", flush=True)
        count += 1


if __name__ == "__main__":
    main()
