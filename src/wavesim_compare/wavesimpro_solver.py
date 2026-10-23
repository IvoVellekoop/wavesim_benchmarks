from __future__ import annotations

import numpy as np
from io import StringIO
from timeit import default_timer
from typing import Callable, Optional
from contextlib import redirect_stdout, redirect_stderr
from wavesim.engine import CupyBackend, NumpyBackend, Medium, shape_like
from wavesimpro import simulate

from .solver import Solver
from .source import Source
from .utilities import results_dict


class WaveSimProSolver(Solver):
    """WaveSimPro solver class for version 1.6.5
    The inputs differ slightly, and are given directly to the simulate function from wavesimpro, which takes the same inputs as the simulate function from wavesim, and has some additional inputs.
    """

    def __init__(
        self,
        *,
        sim_size: shape_like,
        wavelength: float,
        pixel_size: float,
        source: Source,
        boundary_width: float | None = None,
        medium: str = "custom",
        refractive_index_medium1: complex = 1.0 + 0j,
        refractive_index_medium2: complex | None = None,
        permittivity: np.ndarray | None = None,
        pseudo_propagation_distance: float | None = None,
        periodic: tuple[bool, bool, bool] = (False, False, False),
        use_gpu: bool = True,
        wrapping_correction: bool = False,
        **kwargs,
    ):
        self.name = "WaveSimPro"
        print(f"Setting up {self.name}...")
        for key, value in kwargs.items():
            setattr(self, key, value)
        if boundary_width is None:
            boundary_width = 10 * wavelength  # boundary width in micrometer (μm)
        super().__init__(
            medium=medium,
            sim_size=sim_size,
            wavelength=wavelength,
            pixel_size=pixel_size,
            boundary_width=boundary_width,
            refractive_index_medium1=refractive_index_medium1,
            refractive_index_medium2=refractive_index_medium2,
            permittivity=permittivity,
            pseudo_propagation_distance=pseudo_propagation_distance,
            source=source,
        )

        self.periodic = periodic
        self.use_gpu = use_gpu
        self.backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
        self.wrapping_correction = wrapping_correction

        if isinstance(self.n_size, int) or isinstance(self.n_size, float):
            self.n_size = (self.n_size, 1, 1)
        elif isinstance(self.n_size, tuple):
            for _ in range(3 - len(self.n_size)):
                self.n_size = tuple(self.n_size) + (1,)

        super().set_permittivity()

        for _ in range(3 - self.permittivity.ndim):
            self.permittivity = np.expand_dims(self.permittivity, axis=-1)

        self.setup_simulation()

    def setup_simulation(self):
        self.source_values, self.source_position = self.source.generate_source(
            wavelength=self.wavelength,
            pixel_size=self.pixel_size,
            n_size=self.permittivity.shape,
            roi=self.roi,
            backend=self.backend,
            solver="WaveSimPro",
        )

    def simulate(
        self,
        max_iterations: int = 100000,
        threshold: float = 1.0e-6,
        crop_boundaries: bool = True,
        alpha: float = 0.9,
        callback: Optional[Callable] | None = None,
    ) -> tuple[np.ndarray, int, float]:
        print(f"Running {self.name}...")

        start = default_timer()
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            u, iterations, _ = simulate(
                self.permittivity,
                [(self.source_values, self.source_position)],
                self.wavelength,
                self.pixel_size,
                boundary_width=self.boundary_width,
                periodic=self.periodic,
                use_gpu=self.use_gpu,
                max_iterations=max_iterations,
                threshold=threshold,
                alpha=alpha,
                crop_boundaries=crop_boundaries,
                callback=callback,
                pseudo_propagation_distance=(
                    self.pseudo_propagation_distance if self.pseudo_propagation_distance is not None else 0.0
                ),
            )
        end = default_timer()
        sim_time = end - start

        # If vectorial (Maxwell), only output the same polarization component as the source
        if self.source.vectorial:
            u = u[self.source.position[0], ...]

        return results_dict(u, iterations, sim_time)
