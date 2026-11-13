"""
Setup simulation
================
Setup the simulation parameters and run the WaveSim and Meep simulations for both the background medium and the thin film structure. The setup of these two simulations is common in all the examples/tests we want to run. THe only thing changing is the preprocessing of the permittivity profile.
"""

import numpy as np
from wavesim_compare import Source
from wavesim_compare.wavesim_solver import WaveSimSolver

source = Source(
    type="point_source",
    position=[0, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
)
periodic = (False, True, True)


def run_wavesim_simulation(
    sim_size,
    wavelength,
    pixel_size,
    refractive_index_medium1,
    permittivity=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run two WaveSim simulations: one for the background medium and one for the thin film structure."""

    pseudo_propagation_distance = 2 * sim_size / wavelength  # pseudo-propagation distance in wavelengths
    if isinstance(sim_size, (int, float)):
        sim_size = [sim_size]  # convert to list if sim_size is a single value

    # Run the WaveSim simulation for the background medium
    E_bg = WaveSimSolver(
        sim_size=sim_size,
        wavelength=wavelength,
        pixel_size=pixel_size,
        source=source,
        medium="homogeneous",
        refractive_index_medium1=refractive_index_medium1,
        pseudo_propagation_distance=pseudo_propagation_distance,
        periodic=periodic,
    ).simulate()["u"]

    # Run the WaveSim simulation for the thin film structure
    E_tot = WaveSimSolver(
        sim_size=sim_size,
        wavelength=wavelength,
        pixel_size=pixel_size,
        source=source,
        permittivity=permittivity,
        pseudo_propagation_distance=pseudo_propagation_distance,
        periodic=periodic,
    ).simulate()["u"]

    # # In WaveSim, the input for the source is the source distribution (S), not the current density (J). They are related by S = i omega mu_0 J. So the output needs to be scaled.
    # omega = 2 * np.pi * 3e8 / (wavelength * 1e6)  # angular frequency in rad/s
    # mu_0 = 4 * np.pi * 1e-7  # permeability of free space in H/m
    # E_tot = E_tot / (1j * omega * mu_0)  # scale the output to get the electric field distribution

    return E_bg, E_tot


def run_meep_simulation(
    sim_size,
    wavelength,
    pixel_size,
    refractive_index_medium1,
    refractive_index_medium2,
    permittivity=None,
    eps_averaging=True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run two Meep simulations: one for the background medium and one for the thin film structure."""
    from wavesim_compare.meep_solver import MeepSolver
    import meep as mp

    pseudo_propagation_distance = 2 * sim_size / wavelength  # pseudo-propagation distance in wavelengths

    # def material_function(x):
    #     """Define the material function for the thin film structure."""
    #     if film_start <= x <= film_end:
    #         return mp.Medium(epsilon=refractive_index_medium2**2)
    #     else:
    #         return mp.Medium(epsilon=refractive_index_medium1**2)

    # material_function.do_averaging = eps_averaging  # set the averaging attribute for subpixel smoothing

    # Run the Meep simulation for the background medium
    E_bg = MeepSolver(
        sim_size=sim_size,
        wavelength=wavelength,
        pixel_size=pixel_size,
        source=source,
        medium="homogeneous",
        refractive_index_medium1=refractive_index_medium1,
        refractive_index_medium2=refractive_index_medium2,
        pseudo_propagation_distance=pseudo_propagation_distance,
        periodic=periodic,
        eps_averaging=eps_averaging,
    ).simulate()["u"]

    # Run the Meep simulation for the thin film structure
    E_tot = MeepSolver(
        sim_size=sim_size,
        wavelength=wavelength,
        pixel_size=pixel_size,
        source=source,
        # medium="material_function",
        # material_function=material_function,
        refractive_index_medium1=refractive_index_medium1,
        refractive_index_medium2=refractive_index_medium2,
        permittivity=permittivity,
        pseudo_propagation_distance=pseudo_propagation_distance,
        periodic=periodic,
        # single_process=True,  # set to True to avoid issues with multiprocessing in Meep
        eps_averaging=eps_averaging,
    ).simulate()["u"]

    return E_bg, E_tot


def computed_r_t(E_bg, E_tot, idx_start=0, idx_end=None) -> tuple[float, float]:
    """Compute the reflection and transmission coefficients from the WaveSim simulation results."""
    if idx_end is None:
        idx_end = len(E_bg)

    # reflection coefficient is the ratio of the reflected field to the incident field
    r_computed = (E_tot[idx_start] - E_bg[idx_start]) / E_bg[idx_start]

    # transmission coefficient is the ratio of the transmitted field to the incident field
    t_computed = E_tot[idx_end] / E_bg[idx_end]

    return r_computed, t_computed


def scale_to_reference(E_computed: np.ndarray, E_ref: np.ndarray) -> np.ndarray:
    """Scale a computed field by its least-squares complex coefficient."""
    E_computed_64 = np.asarray(E_computed, dtype=np.complex128)
    E_ref_64 = np.asarray(E_ref, dtype=np.complex128)
    scale = np.vdot(E_computed_64, E_ref_64) / np.vdot(E_computed_64, E_computed_64).real
    return E_computed_64 * scale
