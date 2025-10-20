"""
Maxwell's equations for Mie scattering.
=======================================
Test for Maxwell's equations for Mie scattering. 
Compare with reference solution (matlab repo result).
"""

import numpy as np
from time import time
from scipy.io import loadmat
from scipy.signal.windows import tukey
import matplotlib.pyplot as plt

import sys
sys.path.append(".")
from wavesim.simulate import simulate
from wavesim.utilities.create_medium import sphere_permittivity
from wavesim_compare.utilities import relative_error
from wavesim_compare.utilities.plotting import plot_computed_and_reference

mie_sphere_theory = loadmat('examples/mie_sphere_theory_r1.mat')

# Parameters
wavelength = 1.0  # Wavelength in micrometer (μm)
pixel_size = wavelength / 5  # Pixel size in micrometer (μm)
boundary_width = 4  # Boundary width in micrometer (μm)
periodic = (False, False, False)
n_size = (60, 40, 30)  # Size of the simulation domain in pixels
use_gpu = True

# Generate a refractive index map
sphere_radius = 1.0
sphere_epsilon = 1.2**2  # Permittivity of the sphere
bg_epsilon = 1**2  # Permittivity of the background
permittivity, x_r, y_r, z_r = sphere_permittivity(n_size, pixel_size, sphere_radius, sphere_epsilon, bg_epsilon)

# Check that the generated permittivity map matches the one used in the Mie theory calculations
refractive_index = mie_sphere_theory['n_sphere'].astype(np.complex64)
assert relative_error(permittivity, refractive_index**2) < 3.e-5, "Permittivity map does not match the one used for the Mie theory calculations"
del refractive_index

# Create a custom source
# calculate source prefactor
k = np.sqrt(bg_epsilon) * 2 * np.pi / wavelength
prefactor = 2 * k / (1.0j * pixel_size)

# Linearly-polarized apodized plane wave
# (filter edges to reduce diffraction and the source extends into the absorbing boundaries)
src0 = tukey(n_size[0], 0.5).reshape((1, -1, 1, 1))
src1 = tukey(n_size[1], 0.5).reshape((1, 1, -1, 1))
source_values = (prefactor * np.exp(1.0j * k * z_r[0, 0, 0]) * src0 * src1).astype(np.complex64)
source_position = [1, 0, 0, 0]  # 1 for y-polarization

# Check that the generated source matches the one used in the Mie theory calculations
source_amplitude_ = mie_sphere_theory['source_amplitude'].astype(np.complex64)
assert relative_error(source_values[0, ..., 0].T, source_amplitude_) < 1.e-10, "Source does not match the one used for the Mie theory calculations"
del source_amplitude_

# Run the wavesim iteration and get the computed field
start = time()
u_sphere, iterations, residual_norm = simulate(
    permittivity=permittivity,
    sources=[ (source_values, source_position) ], 
    wavelength=wavelength,
    pixel_size=pixel_size,
    boundary_width=boundary_width, 
    periodic=periodic,
    use_gpu=use_gpu
)
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

# Run similar simulation, but without the medium (to get the background field)
permittivity_bg = np.full(n_size, bg_epsilon, dtype=np.complex64)

start = time()
u_bg, iterations, residual_norm = simulate(
    permittivity=permittivity_bg,
    sources=[ (source_values, source_position) ], 
    wavelength=wavelength,
    pixel_size=pixel_size,
    boundary_width=boundary_width,
    periodic=periodic,
    use_gpu=use_gpu
)
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

# Subtract background to get the scattered field
u = (u_sphere - u_bg)#[1, n_size[0]//2, ...]  # 2D section of the y-polarization component to compare with analytical solution

# load results from matlab wavesim for comparison and validation
u_ref = mie_sphere_theory['E_theory'].astype(np.complex64)
print(f"u_ref shape: {u_ref.shape}")
u_ref = np.moveaxis(u_ref, -1, 0)  # Move the first axis to the last position to match the shape of u
print(f"u_ref shape after moveaxis: {u_ref.shape}")
u_ref = u_ref[(1, 0, 2), ...]  # x and y polarization are switched in MATLAB
print(f"u_ref shape: {u_ref.shape}")

assert u.shape == u_ref.shape, \
    f"Shape mismatch: u {u.shape} vs u_ref {u_ref.shape}"

# Compute relative error with respect to the reference solution
re = relative_error(u, u_ref)
print(f"Relative error: {re:.2e}")

# # Plot the results
# plot_computed_and_reference(u, u_ref, pixel_size, re)

# # Plot the results
# plot_computed_and_reference(u[1, n_size[0]//2, ...].T, u_ref[1, n_size[0]//2, ...].T, re, normalize_u=False)

# Plot the results
plot_computed_and_reference(u[0, n_size[0]//2, ...], u_ref[0, n_size[0]//2, ...], pixel_size, re, normalize_u=False, save=True, filename='logs/wavesim_mie_r1_xpol')
plot_computed_and_reference(u[1, n_size[0]//2, ...], u_ref[1, n_size[0]//2, ...], pixel_size, re, normalize_u=False, save=True, filename='logs/wavesim_mie_r1_ypol')

# # Plotting the results
# plt.figure()
# cmap = 'inferno'
# extent = [0, u_ref.shape[3]/5, 0, u_ref.shape[1]/5]

# ax0 = plt.subplot(221)
# plt.imshow(np.abs(u_ref[0, :, u_ref.shape[2]//2, :]), cmap=cmap, extent=extent)
# plt.title('x-polarization (Mie theory)')
# ax0.set_xticklabels([])
# plt.ylabel('x [$\\mu$m]')
# plt.colorbar(fraction=0.031, pad=0.04)

# ax1 = plt.subplot(222)
# plt.imshow(np.abs(u_ref[2, :, u_ref.shape[2]//2, :]), cmap=cmap, extent=extent)
# plt.title('z-polarization (Mie theory)')
# ax1.set_xticklabels([])
# ax1.set_yticklabels([])
# plt.colorbar(fraction=0.031, pad=0.04)

# extent_ = [0, u.shape[3]/pixel_size, 0, u.shape[1]/pixel_size]

# plt.subplot(223)
# plt.imshow(np.abs(u[0, :, u.shape[2]//2, :]), cmap=cmap, extent=extent_)
# plt.title('x-polarization (Macromax)')
# plt.xlabel('z [$\\mu$m]')
# plt.ylabel('x [$\\mu$m]')
# plt.colorbar(fraction=0.031, pad=0.04)

# ax3 = plt.subplot(224)
# plt.imshow(np.abs(u[2, :, u.shape[2]//2, :]), cmap=cmap, extent=extent_)
# plt.title('z-polarization (Macromax)')
# ax3.set_yticklabels([])
# plt.xlabel('z [$\\mu$m]')
# plt.colorbar(fraction=0.031, pad=0.04)

# plt.tight_layout()
# plt.show()
