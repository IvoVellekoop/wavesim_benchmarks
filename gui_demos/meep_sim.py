"""Runs the Meep comparison solver in a separate MPI job for the real-time GUIs (see meep_worker.py)."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Thread

import numpy as np

MEEP_PROCESSES = 6
WORKER = Path(__file__).with_name("meep_worker.py")


def meep_parameters(sim) -> dict:
    """The problem definition shared with WaveSim, taken from a RealtimeSim."""
    return {
        "n": sim.n,
        "size": sim.size,
        "n_bg": sim.n_bg,
        "n_sphere": sim.n_sphere,
        "sphere_loss": sim.sphere_loss,
        "radius": sim.radius,
        "circles": [list(c) for c in sim.circles],
        "wavelength": sim.wavelength,
        "source_pixel": list(sim.source_pixel),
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
