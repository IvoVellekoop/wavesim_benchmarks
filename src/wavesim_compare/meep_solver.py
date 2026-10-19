from __future__ import annotations

import meep as mp
import numpy as np
from typing import Sequence
from timeit import default_timer
from wavesim.engine import NumpyBackend
from wavesim.engine.index_utils import shape_like
from wavesim.utilities.create_source import check_source_parameters
from .solver import Solver
from .source import Source
from .utilities import results_dict

mp.verbosity(0)
# if not mp.is_single_precision():
#     print(
#         "Warning: Meep is not compiled in single precision. For single precision, Meep needs to be compiled from source https://meep.readthedocs.io/en/stable/Build_From_Source/ with the correction configuration settings https://meep.readthedocs.io/en/stable/Build_From_Source/#floating-point-precision-of-the-fields-and-materials-arrays."
#     )


class MeepSolver(Solver):
    """Meep solver class"""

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
        **kwargs,
    ):
        self.geometry: list = [None]

        self.name = "Meep"
        print(f"Setting up {self.name}...")
        for key, value in kwargs.items():
            setattr(self, key, value)
        if boundary_width is None:
            boundary_width = 4 * wavelength  # boundary width in micrometer (μm)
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

        self.resolution = self.wavelength / self.pixel_size
        self.periodic = periodic
        self.k_point = (
            False  # default k-point for non-periodic simulations; will be updated if periodicity is specified
        )
        pml_size = [
            2 * self.boundary_width
        ] * 3  # default PML size in all dimensions; will be updated to 0 for periodic dimensions
        self.boundary_layers = []  # initialize boundary layers list

        if isinstance(self.sim_size, int) or isinstance(self.sim_size, float):
            self.dimensions = 1
            self.cell_size_nonpml = mp.Vector3(0, 0, self.sim_size)
            if self.periodic[0]:
                self.cell_size = mp.Vector3(0, 0, self.sim_size)
                self.k_point = mp.Vector3(0, 0, 0)  # set k-point for periodicity in x-direction
            else:
                self.cell_size = mp.Vector3(0, 0, self.sim_size + 2 * self.boundary_width)
                self.boundary_layers = [mp.PML(self.boundary_width)]
        elif len(self.sim_size) == 2:
            self.dimensions = 2
            self.cell_size_nonpml = mp.Vector3(*self.sim_size, 0)
            for d in range(self.dimensions):
                if self.periodic[d]:
                    pml_size[d] = 0.0  # set PML size to 0 for periodic dimensions
                    self.k_point = mp.Vector3(0, 0, 0)  # set k-point for periodicity in x and/or y direction
                else:
                    if d == 0:
                        self.boundary_layers.append(
                            mp.PML(self.boundary_width, direction=mp.X)
                        )  # set PML for non-periodic x dimension
                    elif d == 1:
                        self.boundary_layers.append(
                            mp.PML(self.boundary_width, direction=mp.Y)
                        )  # set PML for non-periodic y dimension
            self.cell_size = mp.Vector3(*(s + p for s, p in zip(self.sim_size, pml_size[: self.dimensions])), 0)
        elif len(self.sim_size) == 3:
            self.dimensions = 3
            self.cell_size_nonpml = mp.Vector3(*self.sim_size)
            for d in range(self.dimensions):
                if self.periodic[d]:
                    pml_size[d] = 0.0  # set PML size to 0 for periodic dimensions
                    self.k_point = mp.Vector3(0, 0, 0)  # set k-point for periodicity in x, y, and/or z direction
                else:
                    if d == 0:
                        self.boundary_layers.append(
                            mp.PML(self.boundary_width, direction=mp.X)
                        )  # set PML for non-periodic x dimension
                    elif d == 1:
                        self.boundary_layers.append(
                            mp.PML(self.boundary_width, direction=mp.Y)
                        )  # set PML for non-periodic y dimension
                    elif d == 2:
                        self.boundary_layers.append(
                            mp.PML(self.boundary_width, direction=mp.Z)
                        )  # set PML for non-periodic z dimension
            self.cell_size = mp.Vector3(*(s + p for s, p in zip(self.sim_size, pml_size)))
        else:
            raise ValueError(f"Invalid simulation size {self.sim_size}; should be 1, 2, or 3-dimensional")

        self.nonpml_vol = mp.Volume(center=mp.Vector3(), size=self.cell_size_nonpml)

        self.backend = NumpyBackend(np.float32)

        super().set_permittivity()
        self.set_permittivity()
        super().pad_permittivity()
        self.permittivity = self.permittivity.gather().squeeze()
        self.roi = (slice(0, None),) * 3
        self.setup_simulation()

    def set_permittivity(self):
        if isinstance(self.medium, str):
            if self.medium == "homogeneous":
                self.geometry = []
            elif self.medium == "custom":
                assert (
                    self.refractive_index_medium1 is not None
                ), "For a custom permittivity, input a background refractive index (refractive_index_medium1)"
                assert (
                    self.refractive_index_medium2 is not None
                ), "For a custom permittivity, input a refractive index for the foreground/material/structure (refractive_index_medium2)"

                medium1 = self.refractive_index_medium1**2  # convert refractive index to permittivity
                medium2 = self.refractive_index_medium2**2  # convert refractive index to permittivity
                permittivity = self.permittivity.copy()
                if permittivity.dtype != bool or (permittivity.min() != 0 and permittivity.max() != 0):
                    permittivity[np.where(permittivity == medium1)] = 0
                    permittivity[np.where(permittivity == medium2)] = 1
                permittivity = permittivity.real

                self.geometry = [
                    mp.Block(
                        size=self.sim_size,
                        material=mp.MaterialGrid(
                            grid_size=tuple(self.n_size),
                            medium1=mp.Medium(
                                epsilon=medium1.real,
                                D_conductivity=2
                                * np.pi
                                * (1 / self.wavelength)
                                * medium1.imag
                                / medium1.real,  # To set complex permittivity https://meep.readthedocs.io/en/master/Materials/#conductivity-and-complex
                            ),
                            medium2=mp.Medium(
                                epsilon=medium2.real,
                                D_conductivity=2 * np.pi * (1 / self.wavelength) * medium2.imag / medium2.real,
                            ),
                            weights=permittivity,
                            beta=1.0e16,
                        ),
                    )
                ]

    def setup_simulation(self):
        sources, self.component = generate_source_meep(
            self.source,
            self.wavelength,
            self.pixel_size,
            np.asarray(self.n_size),
            self.roi,
            component=getattr(self, "component", mp.Ex),  # pass component=mp.Ez for the scalar (TM) equivalent in 2D
        )
        self.sim = mp.Simulation(
            cell_size=self.cell_size,
            resolution=self.resolution,
            geometry=self.geometry,
            sources=sources,
            dimensions=self.dimensions,
            boundary_layers=self.boundary_layers,
            force_complex_fields=True,
            k_point=self.k_point,
            output_single_precision=True,
        )

        # Set the number of time steps to run for based on pseudopropagation distance and estimated pseudo-propagation distance in wavelengths per iteration
        k_m = (np.sqrt(self.permittivity) * 2 * np.pi / self.wavelength).max()  # maximum wavenumber in the simulation
        self.ppd_per_iter = (
            np.abs(np.pi / (4 * k_m * np.sqrt(self.dimensions))) / self.wavelength
        )  # pseudo-propagation distance in wavelengths per iteration

    def simulate(self, max_iterations: int | None = None, **kwargs) -> tuple[np.ndarray, int, float]:
        print(f"Running {self.name}...")
        self.sim.restart_fields()

        # Take the Fourier transform of Ex using add_dft_fields
        dft_obj = self.sim.add_dft_fields([self.component], 1 / self.wavelength, 0, 1, where=self.nonpml_vol)

        if max_iterations is None:
            max_iterations = int(np.ceil(self.pseudo_propagation_distance / self.ppd_per_iter))

        start = default_timer()
        self.sim.run(until=max_iterations)
        sim_time = default_timer() - start

        # Get the electric field data
        # time-domain solver and then dft to get frequency-domain field
        u = self.sim.get_dft_array(dft_obj, self.component, 0)

        # If PyMeep is installed using conda, it is double precision, so the dtype needs to be converted from double to single precision (np.complex128 -> complex64)
        # (for single precision, meep needs to be compiled from source https://meep.readthedocs.io/en/stable/Build_From_Source/ with the correction configuration settings https://meep.readthedocs.io/en/stable/Build_From_Source/#floating-point-precision-of-the-fields-and-materials-arrays)
        if u.dtype != np.complex64:
            u = u.astype(np.complex64)

        # The numerical solution has extra length of 1 or 2 voxels in each dimension, which needs to be cropped
        roi = [None] * self.dimensions
        for i in range(self.dimensions):
            if (u.shape[i] - self.n_size[i]) == 2:
                roi[i] = slice(1, -1)
            elif (u.shape[i] - self.n_size[i]) == 1:
                roi[i] = slice(0, -1)
            elif (u.shape[i] - self.n_size[i]) == 0:
                roi[i] = slice(None)

        u = u[tuple(roi)]
        assert u.shape == self.n_size, f"shape of u {u.shape} != expected output shape {self.n_size}"

        # The factor below gives the best match with the (analytical 1d) solution
        # u *= (-1j * 1e-2 * 0.78)
        # convert to resolution dependent factor
        u *= -1j * 1e-1 * 1.56 / (self.resolution**self.dimensions)

        iterations = self.sim.timestep()

        return results_dict(u, iterations, sim_time)


def generate_source_meep(
    source: Source,
    wavelength: float,
    pixel_size: float,
    n_size: np.ndarray,
    roi: shape_like,
    position: Sequence[float] | None = None,
    shape: int | float | shape_like | None = None,
    component=mp.Ex,
):

    sim_size = n_size * pixel_size

    p = source.position[0] if source.vectorial else None
    position = np.asarray(source.position) if position is None else np.asarray(position)
    if shape is None:
        if source.shape is None:
            if source.source_values is not None:
                shape = np.asarray(source.source_values.shape) * pixel_size
        else:
            shape = np.asarray(source.shape)
    else:
        shape = np.asarray(shape)

    check_source_parameters(position=position, shape=source.shape, source_plane=source.source_plane)

    if source.type == "point_source":
        return [
            mp.Source(
                mp.GaussianSource(frequency=1 / wavelength, width=1),  # frequency in micrometer^{-1} (μm^{-1})
                component=component,  # electric field component
                center=mp.Vector3(*(sim_size / 2 - position[: len(sim_size)])),
                amplitude=source.amplitude,
            )
        ], component

    dimensions = len(sim_size)
    x, y, z = 0, 0, 0
    if dimensions == 3:
        x, y, z = -sim_size / 2
    elif dimensions == 2:
        x, y = -sim_size / 2
    elif dimensions == 1:
        x = -sim_size / 2
    else:
        raise ValueError("Invalid dimensionality. Problem should be 1, 2, or 3 dimensional")

    assert source.source_plane is not None, "source_plane must be specified for sources other than 'point_source'"
    center = mp.Vector3(
        x=0 if "x" in source.source_plane else x,
        y=0 if "y" in source.source_plane else y,
        z=0 if "z" in source.source_plane else z,
    )

    if source.source_plane == "x":
        size = mp.Vector3(x=shape if isinstance(shape, (int, float)) or shape.shape == () else shape[0])
    elif source.source_plane == "y":
        size = mp.Vector3(y=shape if isinstance(shape, (int, float)) or shape.shape == () else shape[0])
    elif source.source_plane == "z":
        size = mp.Vector3(z=shape if isinstance(shape, (int, float)) or shape.shape == () else shape[0])
    elif source.source_plane == "xy":
        size = mp.Vector3(x=shape[0], y=shape[1])
    elif source.source_plane == "yz":
        size = mp.Vector3(y=shape[0], z=shape[1])
    elif source.source_plane == "xz":
        size = mp.Vector3(x=shape[0], z=shape[1])

    if p == 0:
        component = mp.Ex
    elif p == 1:
        component = mp.Ey
    elif p == 2:
        component = mp.Ez
    else:
        source.vectorial = False
        if dimensions == 1:
            component = mp.Ex
        elif dimensions == 2:
            component = mp.Ez
        else:
            raise ValueError("Invalid polarization axis")

    source_values = source.generate_source(
        wavelength=wavelength, pixel_size=pixel_size, position=position, n_size=n_size, roi=roi
    )
    if source.vectorial:
        source_values = source_values[p, :, :, :]

    if not source.vectorial and dimensions == 2:
        component = mp.Ez
    else:
        component = component

    return [
        mp.Source(
            mp.ContinuousSource(frequency=1 / wavelength),
            component=component,
            center=center,
            size=size,
            amp_data=source_values.gather().astype(np.complex128),
        )
    ], component
