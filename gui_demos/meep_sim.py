"""Runs the Meep comparison solver in a separate MPI job for the real-time GUIs (see meep_worker.py)."""

import sys
import json
import subprocess
import numpy as np
from pathlib import Path
from threading import Thread

from common import pixel_size_for_ppw

MEEP_PROCESSES = 4
MEEP_TARGET_PPW = 20  # points per wavelength in the highest-index material
WORKER = Path(__file__).with_name("meep_worker.py")


def meep_pixel_size(sim) -> float:
    return pixel_size_for_ppw(sim.wavelength, MEEP_TARGET_PPW, sim.n_bg, complex(sim.n_sphere, sim.sphere_loss))


def meep_grid_size(sim) -> int:
    return int(round(sim.size / meep_pixel_size(sim)))


def meep_parameters(sim) -> dict:
    """The problem definition shared with WaveSim, taken from a RealtimeSim."""
    sx, sy = sim.source_pixel
    px = meep_pixel_size(sim)
    return {
        "size": sim.size,
        "pixel_size": px,
        "n_bg": sim.n_bg,
        "n_sphere": sim.n_sphere,
        "sphere_loss": sim.sphere_loss,
        "radius": sim.radius,
        "circles": [list(c) for c in sim.circles],
        "wavelength": sim.wavelength,
        "source_position": [(sx + 0.5) * sim.pixel_size, (sy + 0.5) * sim.pixel_size],
        "ppd": sim.ppd,
    }


class MeepClient:
    """Keeps one ``mpirun`` job alive. Only the newest request is solved: a request made while a solve is running
    replaces any earlier waiting request and is sent as soon as the running solve finishes."""

    def __init__(self, processes: int = MEEP_PROCESSES):
        self.process = subprocess.Popen(
            ["mpirun", "-n", str(processes), sys.executable, str(WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            cwd=WORKER.parent,
        )
        self.busy = False
        self.waiting: dict | None = None
        self.finished: tuple[np.ndarray, float] | None = None
        Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            if line.startswith("DONE"):
                _, seconds, path = line.split(maxsplit=2)
                self.finished = (np.load(path.strip()), float(seconds))
                self.busy = False

    def _send(self, params: dict):
        self.busy = True
        self.process.stdin.write(json.dumps(params) + "\n")
        self.process.stdin.flush()

    def submit(self, params: dict):
        if self.busy:
            self.waiting = params
        else:
            self._send(params)

    def poll(self) -> tuple[np.ndarray, float] | None:
        """Returns the newest finished (field, solve seconds), once; starts the waiting request if there is one."""
        result, self.finished = self.finished, None
        if not self.busy and self.waiting is not None:
            params, self.waiting = self.waiting, None
            self._send(params)
        return result

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=5)
        except Exception:
            self.process.kill()
