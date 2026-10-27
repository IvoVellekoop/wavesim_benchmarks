from __future__ import annotations

import numpy as np
from abc import ABCMeta, abstractmethod
from typing import Any, Callable, Optional, cast

from wavesim.engine import Medium
from wavesim.engine.index_utils import shape_like
from ._array_utils import append_singleton_axes, pad_shape
from .source import Source
from .parallel import MPI_RANKS, NUM_THREADS, VMC_FFT_WORKERS


class Solver(metaclass=ABCMeta):
    """Base class for all simulation backends.

    It defines shared simulation parameters and operations so callers can use
    different solver implementations through one interface.
    """

    backend: Any

    def __init__(
        self,
        *,
        sim_size: shape_like | np.ndarray,
        wavelength: float,
        pixel_size: float,
        boundary_width: float,
        medium: str | np.ndarray,
        refractive_index_medium1: complex,
        refractive_index_medium2: complex | None,
        permittivity: np.ndarray | None = None,
        source: Source,
        pseudo_propagation_distance: float | None = None,
        periodic: tuple[bool, bool, bool] | None = None,
    ):
        """Initialize geometry and physical parameters shared by solver backends.

        Args:
            sim_size: Physical size of the simulation domain.
            wavelength: Wavelength in the solver's length units.
            pixel_size: Grid spacing in the same units as ``wavelength``.
            boundary_width: Absorbing-boundary width.
            medium: Medium preset or ``"custom"`` for a supplied permittivity.
            refractive_index_medium1: Background refractive index.
            refractive_index_medium2: Optional foreground refractive index.
            permittivity: Optional custom permittivity array.
            source: Source specification.
            pseudo_propagation_distance: Optional propagation distance used to
                derive a simulation iteration limit.
            periodic: Periodicity along the three spatial axes.

        Raises:
            ValueError: If the grid spacing is at least half a wavelength.
        """
        self.num_threads = NUM_THREADS
        self.mpi_ranks = MPI_RANKS
        self.vmc_fft_workers = VMC_FFT_WORKERS
        self.periodic = periodic
        self.medium = medium
        self.sim_size = sim_size
        self.wavelength = wavelength
        self.pixel_size = float(pixel_size)
        self.boundary_width = boundary_width
        self.refractive_index_medium1 = refractive_index_medium1
        self.refractive_index_medium2 = refractive_index_medium2
        self.permittivity = permittivity
        self.pseudo_propagation_distance = pseudo_propagation_distance
        self.source = source

        self.roi = None

        if self.pixel_size >= self.wavelength / 2:
            raise ValueError("Pixel size must be < wavelength/2")

        self.n_size = np.round(np.array(sim_size) / pixel_size)
        if isinstance(sim_size, int) or isinstance(sim_size, float):
            self.n_size = (int(self.n_size),)
        else:
            self.n_size = tuple(self.n_size.astype(int))

        self.boundary_width_voxels = np.round(np.asarray(self.boundary_width) / self.pixel_size).astype(int)

    def set_permittivity(self):
        """Initialize permittivity for supported named medium presets."""
        if isinstance(self.medium, str):
            if self.medium == "homogeneous":
                self.permittivity = np.full(
                    shape=tuple(self.n_size), fill_value=self.refractive_index_medium1**2, dtype=np.complex64
                )
            elif self.medium == "custom":
                assert self.permittivity is not None, "For a custom permittivity, input a permittivity array"

    def pad_permittivity(self):
        """Add absorbing boundaries and record the original-domain slices.

        Raises:
            ValueError: If permittivity has not been initialized.
        """
        if self.permittivity is None:
            raise ValueError("Permittivity must be set before padding")

        self.permittivity = append_singleton_axes(cast(np.ndarray, self.permittivity), 3)

        medium = Medium(
            permittivity=self.permittivity,
            boundary_widths=self.boundary_width_voxels,
            periodic=self.periodic,
            pixel_size=self.pixel_size,
            backend=self.backend,
        )

        self.permittivity = medium.permittivity
        self.roi = medium.roi_slices

    def get_roi(self):
        """Set slices selecting the unpadded region of the permittivity array.

        Raises:
            ValueError: If permittivity has not been initialized.
        """
        if self.permittivity is None:
            raise ValueError("Permittivity must be set before getting the ROI")

        self.roi = tuple(
            slice(self.boundary_width_voxels, None if self.boundary_width_voxels == 0 else -self.boundary_width_voxels)
            for _ in range(self.permittivity.ndim)
        )
        for _ in range(3 - self.permittivity.ndim):
            self.roi += (slice(0, None),)

    @staticmethod
    def _three_dimensional_grid_shape(n_size: tuple[int, ...]) -> tuple[int, ...]:
        """Extend grid dimensions with singleton axes to three dimensions."""
        return pad_shape(n_size, 3)

    @abstractmethod
    def setup_simulation(self):
        """Prepare backend-specific simulation state."""
        ...

    @abstractmethod
    def simulate(
        self,
        max_iterations: int | None,
        threshold: float,
        crop_boundaries: bool,
        alpha: float,
        callback: Optional[Callable],
    ) -> dict[str, np.ndarray | int | float | None]:
        """Run the simulation and return its field and execution metrics.

        Args:
            max_iterations: Maximum number of iterations.
            threshold: Convergence threshold.
            crop_boundaries: Whether to remove absorbing boundaries from output.
            alpha: Backend-specific iteration parameter.
            callback: Optional callback invoked during iteration.

        Returns:
            A mapping containing the computed field, iteration count, and
            simulation time.
        """
        ...
