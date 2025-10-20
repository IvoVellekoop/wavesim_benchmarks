"""
Macromax mie sphere (radius 1 μm)
=================================
Test to compare Macromax with the Mie sphere analytical solution.

The solutions don't match due to some scaling differences.
"""

import sys
import time
import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt

sys.path.append('.')
import macromax
from macromax.bound import LinearBound  # for absorbing boundary
from wavesim_compare.utilities import relative_error
from wavesim_compare.utilities.plotting import plot_computed_and_reference

mie_sphere_theory = loadmat('examples/mie_sphere_theory_r1.mat')

wavelength = 1e-6  # Wavelength in meters (1 μm)
sample_pitch = wavelength / 5

boundary_thickness = 4 * wavelength  # Boundary thickness in wavelengths
boundary_width = int(boundary_thickness / sample_pitch)
n_size = (60, 40, 30)  # Size of the simulation domain in pixels

# Define the grid shape
grid_shape = (n_size[0] + 2 * boundary_width, 
              n_size[1] + 2 * boundary_width, 
              n_size[2] + 2 * boundary_width)

grid = macromax.Grid(shape=grid_shape, step=sample_pitch)
print(f"Grid shape: {grid.shape}")
bound = LinearBound(grid, thickness=boundary_thickness, max_extinction_coefficient=0.25)

# Import the refractive index distribution from a .mat file
refractive_index = mie_sphere_theory['n_sphere'].astype(np.complex64)
refractive_index = np.pad(refractive_index,
                         ((boundary_width, boundary_width),
                          (boundary_width, boundary_width),
                          (boundary_width, boundary_width)),
                          mode='edge')
                        #  mode='constant', constant_values=1)  # Pad with 1 (vacuum refractive index)
print(f"Refractive index shape: {refractive_index.shape}")
refractive_index = refractive_index[np.newaxis, np.newaxis, ...]  # Define an isotropic material
print(f"Refractive index shape after adding new axes: {refractive_index.shape}")

# Define the source on the same grid
source_polarization = np.array([0, 1, 0])[:, np.newaxis, np.newaxis, np.newaxis]  # y-polarized
source = np.zeros(grid.shape, dtype=np.complex64)
print(f"Source shape: {source.shape}")
source_amplitude = mie_sphere_theory['source_amplitude']
print(f"(Imported) Source amplitude shape: {source_amplitude.shape}")
source_amplitude = np.pad(source_amplitude,
                         ((boundary_width, boundary_width),
                          (boundary_width, boundary_width)),
                         mode='constant', constant_values=0)  # Pad with 0
print(f"Source amplitude shape after padding: {source_amplitude.shape}")
source[..., 0] = source_amplitude.T
print(f"Source shape: {source.shape}")
source = source_polarization * source  # The source is a vectorial source, so we need to multiply it by the polarization vector
print(f"Source shape after polarization multiplication: {source.shape}")

# The electric field calculation is done here
callback=lambda s: s.residue > 1e-6 and s.iteration < 1e4  # Optional callback to monitor the convergence of the iterative solver.

start_time = time.perf_counter()
solution = macromax.solve(grid, vectorial=True, vacuum_wavelength=wavelength,
                          source_distribution=source,
                          refractive_index=refractive_index, 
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
                            refractive_index=1,  # Background refractive index (vacuum)
                            bound=bound, dtype=np.complex64, callback=callback)
print("Calculation time: %0.3fs." % (time.perf_counter() - start_time))

print(solution_bg.vectorial, solution_bg.iteration, solution_bg.residue, solution_bg.previous_update_norm)
print(f"Background field shape: {solution_bg.E.shape}")

background = solution_bg.E
print(f"Background shape: {background.shape}")

E_scattered = field - background  # Extract the scattered field
E_scattered = E_scattered * 1e12
print(f"E_scattered shape: {E_scattered.shape}")

roi = (slice(boundary_width, -boundary_width) for _ in range(3))
E_scattered = E_scattered[:, *roi]
print(f"E_scattered shape after ROI: {E_scattered.shape}")

# Load analytical solution
E_theory = mie_sphere_theory['E_theory']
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
# plot_computed_and_reference(E_scattered[1, ..., 14], E_theory[1, ..., 14], re, normalize_u=False)

# Plotting the results
plt.figure()
cmap = 'inferno'
extent = [0, E_theory.shape[3]/5, 0, E_theory.shape[1]/5]

ax0 = plt.subplot(221)
plt.imshow(np.abs(E_theory[0, :, E_theory.shape[2]//2, :]), cmap=cmap, extent=extent)
plt.title('x-polarization (Mie theory)')
ax0.set_xticklabels([])
plt.ylabel('x [$\\mu$m]')
plt.colorbar(fraction=0.031, pad=0.04)

ax1 = plt.subplot(222)
plt.imshow(np.abs(E_theory[2, :, E_theory.shape[2]//2, :]), cmap=cmap, extent=extent)
plt.title('z-polarization (Mie theory)')
ax1.set_xticklabels([])
ax1.set_yticklabels([])
plt.colorbar(fraction=0.031, pad=0.04)

plt.subplot(223)
plt.imshow(np.abs(E_scattered[0, :, E_scattered.shape[2]//2, :]), cmap=cmap, extent=extent)
plt.title('x-polarization (Macromax)')
plt.xlabel('z [$\\mu$m]')
plt.ylabel('x [$\\mu$m]')
plt.colorbar(fraction=0.031, pad=0.04)

ax3 = plt.subplot(224)
plt.imshow(np.abs(E_scattered[2, :, E_scattered.shape[2]//2, :]), cmap=cmap, extent=extent)
plt.title('z-polarization (Macromax)')
ax3.set_yticklabels([])
plt.xlabel('z [$\\mu$m]')
plt.colorbar(fraction=0.031, pad=0.04)

plt.suptitle(f'Relative error: {re:.2e}')
plt.tight_layout()
plt.show()
