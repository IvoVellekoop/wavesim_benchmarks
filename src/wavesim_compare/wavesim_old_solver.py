from __future__ import annotations

import wavesim_old

import numpy as np
from timeit import default_timer
from typing import Callable, Optional
from wavesim.engine.index_utils import shape_like
from wavesim.engine import CupyBackend, NumpyBackend
from .solver import Solver
from .source import Source
from .utilities import results_dict


class WaveSimOldSolver(Solver):
    """Run simulations with WaveSim v0.2.0a1 and its dispatch interface."""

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
        """Configure a simulation using the legacy WaveSim backend.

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
        self.name = "WaveSimOld"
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
        self.backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
        self.factory = wavesim_old.engine.CupyArray if use_gpu else wavesim_old.engine.NumpyArray
        self.wrapping_correction = wrapping_correction

        self.n_size = self._three_dimensional_grid_shape(self.n_size)

        super().set_permittivity()
        if self.permittivity is None:
            raise ValueError("Permittivity must be set before configuring WaveSimOld")
        super().pad_permittivity()
        self.setup_simulation()

    def setup_simulation(self):
        """Prepare the legacy domain, padded medium, and source arrays."""
        if self.permittivity is None:
            raise ValueError("Permittivity must be set before configuring WaveSimOld")
        if self.roi is None:
            raise ValueError("ROI must be set before configuring WaveSimOld")
        self.sources = self.source.generate_source(
            wavelength=self.wavelength,
            pixel_size=self.pixel_size,
            n_size=self.permittivity.shape,
            roi=self.roi,
            backend=self.factory,
            solver="WaveSimOld",
        )

        if self.source.vectorial:
            domain_ = wavesim_old.maxwelldomain.Maxwell
            # Add polarization dimension to roi
            self.roi = (slice(None),) + self.roi
        else:
            domain_ = wavesim_old.helmholtzdomain.Helmholtz

        self.periodic = [True, True, True] if not self.wrapping_correction else self.periodic

        self.domain = domain_(
            permittivity=self.factory(self.permittivity.gather()),
            pixel_size=self.pixel_size,
            wavelength=self.wavelength,
            periodic=self.periodic,
        )

        # temporary workaround. shift should be a scalar irrespective of ndim.
        # Update: not linked to ndim, but to vectorial (MaxwellDomain) vs scalar (HelmholtzDomain).
        # Shift is a scalar for vectorial (Maxwell) and tensor for Helmholtz.
        # TODO To correct in wavesim_py
        if self.source.vectorial:
            k0 = np.sqrt((self.domain.shift - 1) / self.domain.scale).real
        else:
            k0 = np.sqrt((self.domain.shift.gather()[0, 0, 0] - 1) / self.domain.scale).real
        c = self.domain.scale
        self.ppd_per_iter = np.abs(2 * k0 * c)  # pseudo-propagation distance in wavelengths per iteration

    def simulate(
        self,
        max_iterations: int | None = None,
        threshold: float = 1.0e-16,
        crop_boundaries: bool = True,
        alpha: float = 0.75,
        callback: Optional[Callable] | None = None,
    ) -> dict[str, np.ndarray | int | float | None]:
        """Run the legacy WaveSim solver and return the field and metrics.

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

        Raises:
            ValueError: If neither an iteration limit nor propagation
                distance is configured.
        """
        print(f"Running {self.name}...")
        if max_iterations is None:
            if self.pseudo_propagation_distance is None:
                raise ValueError("pseudo_propagation_distance or max_iterations is required")
            max_iterations = int(np.ceil(self.pseudo_propagation_distance / self.ppd_per_iter))

        start = default_timer()
        u, iterations, _ = wavesim_old.iteration.preconditioned_richardson(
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
            if self.roi is None:
                raise ValueError("ROI must be set before cropping the simulated field")
            u = u[tuple(self.roi)].squeeze()

        # If vectorial (Maxwell), only output the same polarization component as the source
        if self.source.vectorial:
            u = u[self.source.position[0], ...]

        return results_dict(u, iterations, sim_time)
