from __future__ import annotations

import macromax
import numpy as np
from timeit import default_timer
from typing import cast
from macromax.backend import config as configure_backend
from macromax.bound import LinearBound
from wavesim.engine import CupyBackend, NumpyBackend, SparseArray
from wavesim.engine.index_utils import shape_like
from .solver import Solver
from .source import Source
from .utilities import um, results_dict


class MacroMaxSolver(Solver):
    """Run simulations with the MacroMax solver."""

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
        periodic: tuple[bool, bool, bool] | None = None,
        use_gpu: bool = True,
        **kwargs,
    ):
        """Configure a MacroMax simulation.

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
            use_gpu: Whether to configure the GPU backend.
            **kwargs: Additional solver-specific attributes.
        """
        self.name = "MacroMax"
        print(f"Setting up {self.name}...")
        if pseudo_propagation_distance is not None:
            pseudo_propagation_distance *= um
        periodic = (False, False, False) if periodic is None else periodic
        for key, value in kwargs.items():
            setattr(self, key, value)
        if boundary_width is None:
            boundary_width = 10 * wavelength  # boundary width in micrometer (μm)
        super().__init__(
            medium=medium,
            sim_size=np.array(sim_size) * um,
            wavelength=wavelength * um,
            pixel_size=pixel_size * um,
            boundary_width=boundary_width * um,
            refractive_index_medium1=refractive_index_medium1,
            refractive_index_medium2=refractive_index_medium2,
            permittivity=permittivity,
            pseudo_propagation_distance=pseudo_propagation_distance,
            source=source,
            periodic=periodic,
        )

        if isinstance(self.sim_size, int) or isinstance(self.sim_size, float):
            self.dimensions = 1
        elif len(self.sim_size) == 2:
            self.dimensions = 2
        elif len(self.sim_size) == 3:
            self.dimensions = 3
        else:
            raise ValueError(f"Invalid simulation size {self.sim_size}; should be 1, 2, or 3-dimensional")

        if use_gpu:
            configure_backend(type="torch", device="cuda")
            self.backend = CupyBackend(np.float32)
        else:
            configure_backend(type="numpy")
            self.backend = NumpyBackend(np.float32)

        super().set_permittivity()
        if self.permittivity is None:
            raise ValueError("Permittivity must be set before configuring MacroMax")
        self.pad_permittivity()
        permittivity = cast(np.ndarray, self.permittivity)

        # Grid
        self.grid_shape = permittivity.squeeze().shape
        self.grid = macromax.Grid(shape=self.grid_shape, step=self.pixel_size)

        # absorbing boundary
        periodic = cast(tuple[bool, bool, bool], self.periodic)
        self.bound = LinearBound(
            self.grid,
            thickness=tuple([self.boundary_width] if not p else [0] for p in periodic[: self.dimensions]),
        )
        self.setup_simulation()

    def pad_permittivity(self):
        """Pad non-periodic axes and store slices for the original domain.

        Raises:
            ValueError: If permittivity has not been initialized.
        """
        if self.permittivity is None:
            raise ValueError("Permittivity must be set before applying boundary padding")
        periodic = cast(tuple[bool, bool, bool], self.periodic)
        self.permittivity = np.pad(
            self.permittivity,
            tuple(
                (int(self.boundary_width_voxels), int(self.boundary_width_voxels)) if not p else (0, 0)
                for p in periodic[: self.dimensions]
            ),
            mode="edge",
        )
        self.roi = tuple(
            slice(self.boundary_width_voxels, -self.boundary_width_voxels) if not p else slice(0, None)
            for p in periodic[: self.dimensions]
        )
        self.roi += (slice(0, None),) * (3 - self.permittivity.ndim)

    def setup_simulation(self):
        """Prepare the MacroMax grid, absorbing boundary, and source."""
        if self.permittivity is None:
            raise ValueError("Permittivity must be set before configuring MacroMax")
        permittivity = cast(np.ndarray, self.permittivity)
        position = tuple(
            float(coordinate) if index < self.source.vectorial else float(coordinate) * um
            for index, coordinate in enumerate(self.source.position)
        )
        shape = np.array(self.source.shape) * um if self.source.shape is not None else self.source.shape
        if self.roi is None:
            raise ValueError("ROI must be set before configuring MacroMax")

        sources = (
            cast(
                SparseArray,
                self.source.generate_source(
                    wavelength=self.wavelength,
                    pixel_size=self.pixel_size,
                    n_size=permittivity.shape,
                    roi=self.roi,
                    backend=self.backend,
                    position=position,
                    shape=cast(shape_like | None, shape),
                ),
            )
            .gather()
            .squeeze()
        )

        self.solution = macromax.Solution(
            grid=self.grid,
            vectorial=bool(self.source.vectorial),
            vacuum_wavelength=self.wavelength,
            source_distribution=sources,
            epsilon=permittivity.squeeze(),
            bound=self.bound,
            dtype=np.complex64,
        )

        # Compute the pseudo-propagation distance per iteration.
        # It is determined by the decay of the Green's function kernel,
        # which is controlled by the imaginary part of self.solution._Solution__alpha

        # The Green's function kernel decays as exp(-kappa * k0 * r)
        # where kappa = sqrt(self.solution._Solution__alpha.imag) approximately for large distances
        alpha = cast(complex, getattr(self.solution, "_Solution__alpha"))
        kappa = np.sqrt(alpha.imag)

        # 1/e decay length (where field amplitude drops to 1/e)
        decay_length = 1.0 / (kappa * self.solution.wavenumber)  # in micrometers (μm)

        # Effective pseudo-propagation distance (often taken as ~2-3 decay lengths)
        self.ppd_per_iter = (
            2.0 * decay_length
        )  # The factor has been chosen empirically as it matches WaveSim simulation results

    def simulate(
        self, max_iterations: int | None = None, threshold: float = 1.0e-4, crop_boundaries: bool = True, **kwargs
    ) -> dict[str, np.ndarray | int | float | None]:
        """Run MacroMax and return the computed field and execution metrics.

        Args:
            max_iterations: Maximum iterations; derived from propagation
                distance when omitted.
            threshold: Convergence threshold.
            crop_boundaries: Whether to remove absorbing boundaries.
            **kwargs: Reserved for backend-specific options.

        Returns:
            A mapping containing the field, iteration count, and simulation
            time.
        """
        print(f"Running {self.name}...")
        if max_iterations is None:
            if self.pseudo_propagation_distance is None:
                raise ValueError("pseudo_propagation_distance or max_iterations is required")
            max_iterations = int(np.ceil(self.pseudo_propagation_distance / self.ppd_per_iter))

        self.solution.E = 0.0

        start = default_timer()
        self.solution = self.solution.solve(callback=lambda s: s.residue > threshold and s.iteration < max_iterations)
        sim_time = default_timer() - start
        u = cast(np.ndarray, np.asarray(self.solution.E).squeeze())

        # Only output the same polarization component as the source
        if self.source.vectorial:
            u = u[int(self.source.position[0]), ...]

        # crop the field
        if crop_boundaries:
            # ndim = self.permittivity.ndim  # + source.vectorial  # permittivity dims + if vectorial, polarization dim
            # u = u[*self.roi[:ndim]]
            u = u[tuple(self.roi[: self.dimensions])]

        u = u * 1e12  # Scale to Volt·micrometer^{-1} (V·μm^{-1})

        iterations = self.solution.iteration
        if iterations < max_iterations:
            print(
                f"Actual iterations ({iterations}) < Max iterations ({max_iterations}). Reached residual {self.solution.residue:.2e} (threshold {threshold:.2e})"
            )

        return results_dict(u, iterations, sim_time)
