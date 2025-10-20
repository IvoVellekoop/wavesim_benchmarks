import sys
import time
import numpy as np
from scipy.io import loadmat
from scipy.signal.windows import tukey
import matplotlib.pyplot as plt

sys.path.append('.')
import macromax
from macromax.bound import LinearBound  # for absorbing boundary
from wavesim_compare.utilities import create_sphere, relative_error
from wavesim_compare.utilities.plotting import plot_computed_and_reference

mie_sphere_theory = loadmat('examples/mie_sphere_theory_r6.mat')

wavelength = 1e-6  # Wavelength in meters (1 um)
sample_pitch = wavelength / 5

boundary_thickness = 4 * wavelength  # Boundary thickness in wavelengths
boundary_width = int(boundary_thickness / sample_pitch)
n_size = (120, 120, 120)  # Size of the simulation domain in pixels

# Define the grid shape
grid_shape = (n_size[0] + 2 * boundary_width, 
              n_size[1] + 2 * boundary_width, 
              n_size[2] + 2 * boundary_width)

grid = macromax.Grid(shape=grid_shape, step=sample_pitch)
print(f"Grid shape: {grid.shape}")
bound = LinearBound(grid, thickness=boundary_thickness, max_extinction_coefficient=0.25)

# Generate a refractive index map
sphere_radius = 6.0
sphere_epsilon = 1.2**2  # Permittivity of the sphere
bg_epsilon = 1**2  # Permittivity of the background
permittivity, x_r, y_r, z_r = create_sphere(n_size, (sample_pitch * 1.e+6), sphere_radius, sphere_epsilon, bg_epsilon)
print(f"Permittivity shape: {permittivity.shape}")
permittivity = np.pad(
  permittivity, ((boundary_width, boundary_width), (boundary_width, boundary_width), (boundary_width, boundary_width)), 
  mode='edge')
print(f"Permittivity shape: {permittivity.shape}")
permittivity = permittivity[np.newaxis, np.newaxis, ...]  # Define an isotropic material
print(f"Permittivity shape: {permittivity.shape}")

# Check that the generated permittivity map matches the one used in the Mie theory calculations
refractive_index = mie_sphere_theory['n_sphere'].astype(np.complex64)
roi = (slice(boundary_width, -boundary_width) for i in range(3))
assert relative_error(permittivity[0,0,*roi], refractive_index**2) < 1.e-5, "Permittivity map does not match the one used for the Mie theory calculations"

# Source term
# calculate source prefactor
k = np.sqrt(bg_epsilon) * 2 * np.pi / (wavelength * 1.e+6)
prefactor = 2 * k / (1.0j * (sample_pitch * 1.e+6))

# Linearly-polarized apodized plane wave
# (filter edges to reduce diffraction and the source extends into the absorbing boundaries)
src0 = tukey(n_size[0], 0.5).reshape((1, -1, 1, 1))
src1 = tukey(n_size[1], 0.5).reshape((1, 1, -1, 1))

source_amplitude = (prefactor * np.exp(1.0j * k * z_r[0, 0, 0]) * src0 * src1).astype(np.complex64)
print(f"Source amplitude shape: {source_amplitude.shape}")

# Check that the generated source matches the one used in the Mie theory calculations
source_amplitude_ = mie_sphere_theory['source_amplitude'].astype(np.complex64)
assert relative_error(source_amplitude[0, ..., 0], source_amplitude_) < 1.e-10, "Source does not match the one used for the Mie theory calculations"

source_amplitude = np.pad(
  source_amplitude, ((0, 0), (boundary_width, boundary_width), (boundary_width, boundary_width), (0, 0)),
  mode='constant', constant_values=0
)  # Pad with 0
print(f"Source amplitude shape: {source_amplitude.shape}")

source = np.zeros((3, *grid.shape), dtype=np.complex64)
print(f"Source shape: {source.shape}")
source[1, ..., boundary_width] = source_amplitude.squeeze()
print(f"Source shape: {source.shape}")

# The electric field calculation is done here
callback=lambda s: s.residue > 1e-6 and s.iteration < 1e4  # Optional callback to monitor the convergence of the iterative solver.

start_time = time.perf_counter()
solution = macromax.solve(grid, vectorial=True, vacuum_wavelength=wavelength,
                          source_distribution=source,
                          epsilon=permittivity, 
                          bound=bound, dtype=np.complex64, callback=callback)
print("Calculation time: %0.3fs." % (time.perf_counter() - start_time))

print(solution.vectorial, solution.iteration, solution.residue, solution.previous_update_norm)
print(f"Solution.E shape: {solution.E.shape}")

field = solution.E
print(f"Field shape: {field.shape}")

# Compute the background field
print("Calculating the background field...")
start_time = time.perf_counter()
solution_bg = macromax.solve(grid, vectorial=True, vacuum_wavelength=wavelength,
                            source_distribution=source,
                            epsilon=bg_epsilon,  # Background refractive index (vacuum)
                            bound=bound, dtype=np.complex64, callback=callback)
print("Calculation time: %0.3fs." % (time.perf_counter() - start_time))

print(solution_bg.vectorial, solution_bg.iteration, solution_bg.residue, solution_bg.previous_update_norm)
print(f"Background field shape: {solution_bg.E.shape}")

background = solution_bg.E
print(f"Background shape: {background.shape}")

E_scattered = field - background  # Extract the scattered field
E_scattered *= 1e+12
print(f"E_scattered shape: {E_scattered.shape}")

roi = (slice(boundary_width, -boundary_width) for i in range(3))
E_scattered = E_scattered[:, *roi]
print(f"E_scattered shape after ROI: {E_scattered.shape}")

E_theory = mie_sphere_theory['E_theory'].astype(np.complex64)
print(f"E_theory shape: {E_theory.shape}")
E_theory = np.moveaxis(E_theory, -1, 0)  # Move the first axis to the last position to match the shape of E_scattered
print(f"E_theory shape after moveaxis: {E_theory.shape}")
E_theory = E_theory[(1, 0, 2), ...]  # x and y polarization are switched in MATLAB
print(f"E_theory shape: {E_theory.shape}")

assert E_scattered.shape == E_theory.shape, \
    f"Shape mismatch: E_scattered {E_scattered.shape} vs E_theory {E_theory.shape}"

re = relative_error(E_scattered, E_theory)
print(f"Relative error: {re:.2e}")

# # Plot the results
# plot_computed_and_reference(E_scattered[1, n_size[0]//2, ...].T, E_theory[1, n_size[0]//2, ...].T, re, normalize_u=False)

# Plot the results
plot_computed_and_reference(E_scattered[0, n_size[0]//2, ...], E_theory[0, n_size[0]//2, ...], pixel_size=sample_pitch, re=re, normalize_u=False, show=False, save=True, filename='logs/macromax_mie_r6_xpol')
plot_computed_and_reference(E_scattered[1, n_size[0]//2, ...], E_theory[1, n_size[0]//2, ...], pixel_size=sample_pitch, re=re, normalize_u=False, show=False, save=True, filename='logs/macromax_mie_r6_ypol')
plot_computed_and_reference(E_scattered[2, n_size[0]//2, ...], E_theory[2, n_size[0]//2, ...], pixel_size=sample_pitch, re=re, normalize_u=False, show=False, save=True, filename='logs/macromax_mie_r6_zpol')


# # Plotting the results
# plt.figure()
# cmap = 'inferno'
# extent = [0, E_theory.shape[3]/5, 0, E_theory.shape[1]/5]

# ax0 = plt.subplot(221)
# plt.imshow(np.abs(E_theory[0, :, E_theory.shape[2]//2, :]), cmap=cmap, extent=extent)
# plt.title('x-polarization (Mie theory)')
# ax0.set_xticklabels([])
# plt.ylabel('x [$\\mu$m]')
# plt.colorbar(fraction=0.031, pad=0.04)

# ax1 = plt.subplot(222)
# plt.imshow(np.abs(E_theory[2, :, E_theory.shape[2]//2, :]), cmap=cmap, extent=extent)
# plt.title('z-polarization (Mie theory)')
# ax1.set_xticklabels([])
# ax1.set_yticklabels([])
# plt.colorbar(fraction=0.031, pad=0.04)

# extent_ = [0, E_scattered.shape[3]/(sample_pitch*1.e+6), 0, E_scattered.shape[1]/(sample_pitch*1.e+6)]

# plt.subplot(223)
# plt.imshow(np.abs(E_scattered[0, :, E_scattered.shape[2]//2, :]), cmap=cmap, extent=extent_)
# plt.title('x-polarization (Macromax)')
# plt.xlabel('z [$\\mu$m]')
# plt.ylabel('x [$\\mu$m]')
# plt.colorbar(fraction=0.031, pad=0.04)

# ax3 = plt.subplot(224)
# plt.imshow(np.abs(E_scattered[2, :, E_scattered.shape[2]//2, :]), cmap=cmap, extent=extent_)
# plt.title('z-polarization (Macromax)')
# ax3.set_yticklabels([])
# plt.xlabel('z [$\\mu$m]')
# plt.colorbar(fraction=0.031, pad=0.04)

# plt.tight_layout()
# plt.show()
