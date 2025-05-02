import time
import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt

import macromax
from macromax.bound import LinearBound  # for absorbing boundary
from wavesim_compare.utilities import relative_error

# # Define the sampling grid
# # x_range = 50e-9 * np.arange(1000)  # 1000 points from 0 to 4.995e-5 m with 50 nm spacing
# ## OR
# data_shape = (200, 400)
# sample_pitch = 50e-9  # or (50e-9, 50e-9) for separate x and y pitches
# grid = macromax.Grid(data_shape, sample_pitch)

wavelength = 1e-6  # Wavelength in meters (1 um)
grid = macromax.Grid(shape=[60, 40, 30], step=wavelength/5)
print(f"Grid shape: {grid.shape}")
bound = LinearBound(grid, thickness=wavelength * 5)  # Absorbing boundary

# Import the refractive index distribution from a .mat file
refractive_index = loadmat('n_sphere.mat')['n_sphere'].astype(np.complex64)
print(f"Refractive index shape: {refractive_index.shape}")
refractive_index = refractive_index[np.newaxis, np.newaxis, ...]  # Define an isotropic material
print(f"Refractive index shape after adding new axes: {refractive_index.shape}")

# # Defining the refractive index distrubution by constructing a glass cylinder
# sphere_r = 5 * wavelength
# sphere_offset_in_meters = 10 * wavelength
# refractive_index = 1 + 0.5 * (np.sqrt(grid[0] ** 2 + (grid[1] - sphere_offset_in_meters) ** 2) < sphere_r)  # Glass cylinder on the right-hand side

# # Displaying the created refractive index distribution
# im = plt.imshow(refractive_index)
# plt.colorbar(im)
# plt.show()

# Define the source on the same grid
source_polarization = np.array([1, 0, 0])[:, np.newaxis, np.newaxis, np.newaxis]  # x-polarized
source = np.zeros(grid.shape, dtype=np.complex64)  # Our source is zero everywhere but in the next point
source_amplitude = loadmat('source_amplitude.mat')['source_amplitude']
source[..., 0] = source_amplitude.T
print(f"Source shape: {source.shape}")
source = source_polarization * source  # The source is a vectorial source, so we need to multiply it by the polarization vector
print(f"Source shape after polarization multiplication: {source.shape}")

# print(source_amplitude)
# print(source_amplitude.shape)

# plt.imshow(source_amplitude.real.T, cmap='inferno')
# plt.colorbar()
# plt.show()

# exit(0)

# source[grid.shape[0] // 2, grid.shape[1] // 4] = 1  # A plane wave source could be defined by a complex-valued distribution on one side of the calculation volume.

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

# E_scattered = field - background  # Extract the scattered field
E_scattered = (field - background) * 1e12  # Extract the scattered field and convert to pW/m^2
print(f"E_scattered shape: {E_scattered.shape}")

E_theory = loadmat('mie_sphere_theory.mat')['E_theory']
print(f"E_theory shape: {E_theory.shape}")
E_theory = np.moveaxis(E_theory, -1, 0)  # Move the first axis to the last position to match the shape of E_scattered
print(f"E_theory shape after moveaxis: {E_theory.shape}")

print(f"Relative error: {relative_error(E_scattered, E_theory):.2e}")

# Displaying the real part of the field
plt.subplot(121)
plt.imshow(E_theory[0, ..., 14].T.real, cmap='inferno')
plt.title('Analytical solution')
plt.colorbar(fraction=0.031, pad=0.04)

plt.subplot(122)
plt.imshow(E_scattered[0, ..., 14].T.real, cmap='inferno')
plt.title('Numerical solution')
plt.colorbar(fraction=0.031, pad=0.04)

plt.tight_layout()
plt.show()


# fig, axs = plt.subplots(dpi=150)
# im = axs.imshow(field[...,14].T.real, cmap='inferno')
# fig.colorbar(im, ax=axs)
# axs.set_title(r"$\Re (E)$")
# plt.show()


# from macromax.utils.display import complex2rgb, grid2extent

# fig, axs = plt.subplots(dpi=150)
# axs.imshow(complex2rgb(field, normalization=3), extent=grid2extent(grid) / 1e-6)  # Display the field amplitude as brightness and its phase as color hue.
# axs.set(xlabel=r'$x [\mu m]$', ylabel=r'$y [\mu m]$', title='scattered field')
# plt.show()