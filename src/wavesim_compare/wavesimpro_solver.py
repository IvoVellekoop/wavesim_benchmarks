from __future__ import annotations

import numpy as np
from io import StringIO
from timeit import default_timer
from typing import Callable, Optional
from contextlib import redirect_stdout, redirect_stderr
from wavesim.engine import CupyBackend, NumpyBackend, shape_like
from wavesimpro import simulate

from ._array_utils import append_singleton_axes
from .solver import Solver
from .source import Source
from .utilities import results_dict


class WaveSimProSolver(Solver):
    """Run simulations with WaveSimPro version 1.6.5.

    WaveSimPro receives its source values and position directly rather than
    through the shared sparse-array representation.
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
        """Configure a WaveSimPro simulation.

        Args:
            sim_size: Physical domain dimensions.
            wavelength: Wavelength in micrometers.
            pixel_size: Grid spacing in micrometers.
            source: Source specification.
            boundary_width: Absorbing-boundary width; defaults to ten
                wavelengths.
            medium: Medium preset or ``"custom"``.
            refractive_index_medium1: Background refractive index.
            refractive_index_medium2: Optional foreground refractive index.
            permittivity: Optional custom permittivity array.
            pseudo_propagation_distance: Optional iteration-limit distance.
            periodic: Periodicity along the three spatial axes.
            use_gpu: Whether to use the CuPy backend.
            wrapping_correction: Whether to disable periodic wrapping.
            **kwargs: Additional solver-specific attributes.
        """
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

        self.n_size = self._three_dimensional_grid_shape(self.n_size)

        super().set_permittivity()

        if self.permittivity is None:
            raise ValueError("Permittivity must be set before configuring WaveSimPro")
        self.permittivity = append_singleton_axes(self.permittivity, 3)

        self.setup_simulation()

    def setup_simulation(self):
        """Generate source values and position in the WaveSimPro format."""
        self.source_values, self.source_position = self.source.generate_source(
            wavelength=self.wavelength,
            pixel_size=self.pixel_size,
            n_size=self.permittivity.shape,
            roi=(),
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
    ) -> dict[str, np.ndarray | int | float | None]:
        """Run WaveSimPro and return its field and execution metrics.

        Args:
            max_iterations: Maximum iterations.
            threshold: Convergence threshold.
            crop_boundaries: Whether to remove absorbing boundaries.
            alpha: Richardson iteration parameter.
            callback: Optional per-iteration callback.

        Returns:
            A mapping-compatible result containing the field, iteration count,
            and simulation time.
        """
        print(f"Running {self.name}...")

        start = default_timer()
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            u, iterations, _ = simulate(
                self.permittivity,
                [(self.source_values, self.source_position)],
                self.wavelength,
                self.pixel_size,
                boundary_width=self.boundary_width,
                boundary_profile="cubic",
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
        u = np.asarray(u)

        # If vectorial (Maxwell), only output the same polarization component as the source
        if self.source.vectorial:
            u = u[int(self.source.position[0]), ...]

        return results_dict(u, iterations, sim_time)
