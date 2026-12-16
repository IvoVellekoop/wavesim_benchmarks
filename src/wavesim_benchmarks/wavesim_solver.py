from __future__ import annotations

import os
import numpy as np
from timeit import default_timer
from typing import Callable, Optional, Sequence, cast

from wavesim.maxwelldomain import Maxwell
from wavesim.helmholtzdomain import Helmholtz
from wavesim.engine.index_utils import shape_like
from wavesim.iteration import preconditioned_richardson
from wavesim.engine import CupyBackend, NumpyBackend, Medium, SparseArray
from ._array_utils import append_singleton_axes
from .solver import Solver
from .source import Source
from .utilities import results_dict


class WaveSimSolver(Solver):
    """Run simulations with WaveSim version 0.3.0."""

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
        wrapping_correction: bool = False,
        **kwargs,
    ):
        """Configure a WaveSim simulation.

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
        self.name = "WaveSim"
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

        os.environ["VMC_FFT_WORKERS"] = str(self.vmc_fft_workers)

        self.periodic = periodic
        self.backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
        self.wrapping_correction = wrapping_correction

        self.n_size = self._three_dimensional_grid_shape(self.n_size)

        super().set_permittivity()

        if self.permittivity is None:
            raise ValueError("Permittivity must be set before configuring WaveSim")
        self.permittivity = append_singleton_axes(self.permittivity, 3)

        self.setup_simulation()

    def setup_simulation(self):
        """Prepare WaveSim's domain, medium, and source arrays."""
        permittivity = self.permittivity
        if isinstance(self.backend, CupyBackend):
            # build the permittivity on the GPU directly; copying from NumPy inside Medium logs a warning on every call
            import cupy as cp

            permittivity = cp.asarray(permittivity)

        self.medium = Medium(
            permittivity=permittivity,
            boundary_widths=self.boundary_width_voxels,
            periodic=self.periodic,
            pixel_size=self.pixel_size,
            backend=self.backend,
        )

        self.roi = self.medium.roi_slices

        self.sources = cast(
            SparseArray,
            self.source.generate_source(
                wavelength=self.wavelength,
                pixel_size=self.pixel_size,
                n_size=self.medium.permittivity.shape,
                roi=cast(Sequence[slice], self.roi),
                backend=self.backend,
            ),
        )

        if self.source.vectorial:
            domain_ = Maxwell
            # Add polarization dimension to roi
            self.roi = (slice(None),) + self.roi
        else:
            domain_ = Helmholtz

        self.periodic = [True, True, True] if not self.wrapping_correction else self.periodic

        self.domain = domain_(permittivity=self.medium, wavelength=self.wavelength)

        # Compute the pseudo-propagation distance per iteration in wavelengths [Osnabrugge et al., 2016; Mache and Vellekoop, 2026]
        k0 = np.sqrt((self.domain.shift - 1) / self.domain.post_scale).real  # background wavenumber
        c = self.domain.post_scale  # scaling factor
        self.ppd_per_iter = np.abs(2 * k0 * c)  # pseudo-propagation distance in wavelengths per iteration

    def simulate(
        self,
        max_iterations: int | None = None,
        threshold: float = 1.0e-16,
        crop_boundaries: bool = True,
        alpha: float = 0.9,
        callback: Optional[Callable] | None = None,
    ) -> dict[str, np.ndarray | int | float]:
        """Run WaveSim iterations and return the computed field and metrics.

        Args:
            max_iterations: Maximum iterations; derived from propagation
                distance when omitted.
            threshold: Convergence threshold.
            crop_boundaries: Whether to remove absorbing boundaries.
            alpha: Richardson iteration parameter.
            callback: Optional per-iteration callback.

        Returns:
            A mapping containing the field, iteration count, and simulation
            time.
        """
        print(f"Running {self.name}...")
        if max_iterations is None:
            max_iterations = int(np.ceil(self.pseudo_propagation_distance / self.ppd_per_iter))

        start = default_timer()
        u, iterations, _ = preconditioned_richardson(
            self.domain,
            self.sources,
            alpha=alpha,
            max_iterations=max_iterations,
            threshold=threshold,
            callback=callback,
        )
        sim_time = default_timer() - start

        # crop the field
        if crop_boundaries:
            u = u[tuple(self.roi)].squeeze()

        # If vectorial (Maxwell), only output the same polarization component as the source
        if self.source.vectorial:
            u = u[int(self.source.position[0]), ...]

        return results_dict(u, iterations, sim_time)
