"""
Compare Fabry-Perot thin film propagation model with a WaveSim simulation
=========================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

from fabry_perot import electric_field_distribution, scale_to_reference
from wavesim_compare import Source
from wavesim_compare.wavesim_solver import WaveSimSolver
from wavesim_compare.utilities import relative_error

# define simulation parameters
sim_size = 10  # size of the simulation domain in wavelengths
wavelength = 1.0  # wavelength of light in vacuum
n_bg = 1.0  # refractive index of the background medium
n_film = 1.5  # refractive index of the thin film
film_start = 4.312
film_end = 4.587
# film_start = 4.0
# film_end = 4.2
film_thickness = film_end - film_start  # thickness of the thin film

# define the ppw (points per wavelength) and pixel size for the simulation

# The ppw is based on two factors: 1. The maximum of the absolute value of the real and imaginary parts of the refractive indices in the simulation domain. This ensures that the highest refractive index is well-resolved. 2. The thickness of the thin film. The thin film should be resolved into integer number of voxels
ppw = max(3 * np.max(np.abs([n_bg, n_film])), int(np.ceil(film_thickness / (wavelength / 10))))
print(f"ppw: {ppw}")
pixel_size = wavelength / ppw  # pixel size in wavelengths

# create a grid
x = np.arange(0, sim_size, pixel_size)  # grid points in wavelengths
# print(x)
print(f"Number of grid points: {len(x)}")

# Generate permittivity profile for the thin film
permittivity = np.ones_like(x, dtype=np.complex128) * n_bg**2  # background permittivity
permittivity[(x >= film_start) & (x <= film_end)] = n_film**2  # thin film permittivity

# get electric field distribution from the analytical expression
E_analytical, r_analytical, t_analytical = electric_field_distribution(
    x, wavelength, n_bg, n_film, film_start, film_end
)

# get electric field distribution from the WaveSim simulation
source = Source(
    type="point_source",
    position=[0, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
)
pseudo_propagation_distance = 2 * sim_size / wavelength  # pseudo-propagation distance in wavelengths
periodic = (False, True, True)  # whether to use periodic boundary conditions in (x, y, z) directions

# get the electric field distribution from the WaveSim simulation for the background medium
E_bg = WaveSimSolver(
    sim_size=[sim_size],
    wavelength=wavelength,
    pixel_size=pixel_size,
    source=source,
    # boundary_width=100 * wavelength,
    medium="homogeneous",
    refractive_index_medium1=n_bg,
    pseudo_propagation_distance=pseudo_propagation_distance,
    periodic=periodic,
).simulate()["u"]

# get the electric field distribution from the WaveSim simulation
E_wavesim = WaveSimSolver(
    sim_size=[sim_size],
    wavelength=wavelength,
    pixel_size=pixel_size,
    source=source,
    # boundary_width=100 * wavelength,
    permittivity=permittivity,
    pseudo_propagation_distance=pseudo_propagation_distance,
    periodic=periodic,
).simulate()["u"]

# # In WaveSim, the input for the source is the source distribution (S), not the current density (J). They are related by S = i omega mu_0 J. So the output needs to be scaled.
# omega = 2 * np.pi * 3e8 / (wavelength * 1e6)  # angular frequency in rad/s
# mu_0 = 4 * np.pi * 1e-7  # permeability of free space in H/m
# E_wavesim = E_wavesim / (1j * omega * mu_0)  # scale the output to get the electric field distribution

# Normalize E_wavesim to have the same maximum amplitude as E_analytical
E_wavesim_scaled = scale_to_reference(E_wavesim, E_analytical)
print(f"Relative error between analytical and WaveSim simulation: {relative_error(E_wavesim_scaled, E_analytical):.2e}")

# Compare the computed r and t with the analytical r and t
idx_start = 0
idx_end = -1
r_computed = (E_wavesim[idx_start] - E_bg[idx_start]) / E_bg[
    idx_start
]  # reflection coefficient is the ratio of the reflected field to the incident field
t_computed = (
    E_wavesim[idx_end] / E_bg[idx_end]
)  # transmission coefficient is the ratio of the transmitted field to the incident field

# computed the analytical r and t with a phase correction factor
k_bg = 2 * np.pi * n_bg / wavelength  # wavenumber in the background medium
k_film = 2 * np.pi * n_film / wavelength  # wavenumber in the thin film

r_analytical *= np.exp(-2j * k_bg * (x[idx_start] - film_start))  # phase correction for the reflected wave
t_analytical *= np.exp(-1j * k_bg * (film_end - x[idx_end]))  # phase correction for the transmitted wave

# print(f"Computed r: {r_computed:.2f}, Analytical r: {r_analytical:.2f}")
# print(f"Computed t: {t_computed:.2f}, Analytical t: {t_analytical:.2f}")

# error between the computed and analytical r and t
r_error = np.abs(r_computed - r_analytical)
t_error = np.abs(t_computed - t_analytical)
print(f"Error in r: {r_error:.2e}, Error in t: {t_error:.2e}")

# Plot the actual structure and the permittivity that is used in the simulation. Plot the permittivity as blocks or voxels
# print(len(x), len(permittivity), len(np.diff(x)))
# exit(0)
plt.figure(figsize=(10, 6))
plt.bar(x, np.real(permittivity), width=np.diff(x)[0], align="edge", color="blue", alpha=0.7)
plt.axvline(film_start, color="red", linestyle="--", label="Film Start")
plt.axvline(film_end, color="green", linestyle="--", label="Film End")
plt.title("Permittivity Profile of the Thin Film")
plt.xlabel("Position (wavelengths)")
plt.ylabel("Permittivity")
plt.legend()
plt.show()
