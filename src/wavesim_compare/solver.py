from __future__ import annotations

import numpy as np
from typing import Callable, Optional
from abc import ABCMeta, abstractmethod
from wavesim.engine.index_utils import shape_like
from wavesim.engine import Medium
from .source import Source


class Solver(metaclass=ABCMeta):
    """Base class for all solvers

    This base class defines the interface for variables/parameters and
    operations that are common for all solvers (WaveSim, MacroMax,
    Meep and any others that are added in the future).

    Solver provides an interface to use, without knowing anything
    about the particular solver.
    """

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
    ):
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

        self.boundary_width_voxels = (np.round(np.asarray(self.boundary_width) / self.pixel_size)).astype(
            int
        )  # Boundary width in voxels

    def set_permittivity(self):
        if isinstance(self.medium, str):
            if self.medium == "homogeneous":
                self.permittivity = np.full(
                    shape=tuple(self.n_size), fill_value=self.refractive_index_medium1**2, dtype=np.complex64
                )
            elif self.medium == "custom":
                assert self.permittivity is not None, "For a custom permittivity, input a permittivity array"

    def pad_permittivity(self):
        for _ in range(3 - self.permittivity.ndim):
            self.permittivity = np.expand_dims(self.permittivity, axis=-1)

        # # permittivity shape adjusted to include the absorbing boundaries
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
        self.roi = tuple(
            slice(self.boundary_width_voxels, None if self.boundary_width_voxels == 0 else -self.boundary_width_voxels)
            for _ in range(self.permittivity.ndim)
        )
        for _ in range(3 - self.permittivity.ndim):
            self.roi += (slice(0, None),)

    @abstractmethod
    def setup_simulation(self): ...

    @abstractmethod
    def simulate(
        self,
        max_iterations: int | None,
        threshold: float,
        crop_boundaries: bool,
        alpha: float,
        callback: Optional[Callable],
    ) -> dict[str, np.ndarray | int | float | None]: ...
