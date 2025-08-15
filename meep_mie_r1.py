"""
Meep mie sphere (radius 1 μm)
=============================
Test to compare Meep with the Mie sphere analytical solution. For Meep,
we take the FFT of the time domain solution.

The source is not the exact same as the one use in the MATLAB Mie
sphere test, so the solution is different, but there is qualitative
agreement for now.
"""

import meep as mp
import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt

from wavesim_compare.utilities import relative_error

wavelength = 1.  # (w) wavelength in μm
center_frequency = 1 / wavelength

sphere_radius = 1  # radius of sphere in μm
sphere_refractive_index = 1.2
sphere_material = mp.Medium(index=sphere_refractive_index)
geometry = [mp.Sphere(radius=sphere_radius, center=mp.Vector3(), material=sphere_material)]
# By default, any place where there are no objects there is air (ε=1),
# although this can be changed by setting the default_material variable. 

step_size = min([sphere_radius, wavelength]) / 10  # Ideally 20, not 10.
print(f'ideal resolution {1/step_size}')
resolution = 1 / step_size  # Grid resolution in pixels per distance unit

dpml = 2  # thickness of PML in μm
pml_layers = [mp.PML(dpml)]

# size for mie sphere simulation for comparison
sx = 12 + 2 * dpml  # size of the cell in x in μm
sy = 8 + 2 * dpml  # size of the cell in y in μm
sz = 6 + 2 * dpml  # size of the cell in z in μm
cell_size = mp.Vector3(sx, sy, sz)  # 3D simulation, length in μm
print(f"Cell size: {cell_size}")  # 16.0 μm x 12.0 μm x 10.0 μm 

nonpml_vol = mp.Volume(
    center=mp.Vector3(),
    size=mp.Vector3(sx - 2 * dpml, sy - 2 * dpml, sz - 2 * dpml)
)

geometry = [
    mp.Sphere(
        radius=sphere_radius,
        center=mp.Vector3(-(sx - 2 * dpml)/2 + 19/5,
                          -(sy - 2 * dpml)/2 + 29/5,
                          -(sz - 2 * dpml)/2 + 14/5),
        # x: 19 pixels from the star, 
        # y: 29 pixels from the start,
        # z: 14 pixels from the start
        material=mp.Medium(index=sphere_refractive_index),
    )
]

# The source is not exactly the same as the one used in the MATLAB Mie sphere test.
# Import that source and inject here as custom source?
sources = [
    mp.Source(
        mp.GaussianSource(frequency=center_frequency, width=wavelength, is_integrated=True),
        component=mp.Ey,  # electric field component
        center=mp.Vector3(0, 0, -sz/2 + dpml),
        size=mp.Vector3(sx, sy, 0)
    )
]

# Run simulation with empty domain and just the source
sim = mp.Simulation(
    resolution=resolution,
    cell_size=cell_size,
    sources=sources,
    force_complex_fields=True,
    boundary_layers=pml_layers,
    geometry=[],
)

# Domain DFT monitor
dft_obj = sim.add_dft_fields([mp.Ey], [center_frequency], where=nonpml_vol)

# Run Meep
sim.run(until_after_sources = 10)  # Runs for 10 "meep units" after source has finished

# Get the electric field data
e_solution_source = sim.get_dft_array(dft_obj, mp.Ey, 0)

# Reset and rerun the simulation with the sphere geometry
sim.reset_meep()
sim = mp.Simulation(
    resolution=resolution,
    cell_size=cell_size,
    sources=sources,
    force_complex_fields=True,
    boundary_layers=pml_layers,
    geometry=geometry,
)

# Domain DFT monitor
dft_obj = sim.add_dft_fields([mp.Ey], [center_frequency], where=nonpml_vol)

# Run the simulation
sim.run(until_after_sources = 10)  # Runs for 10 "meep units" after source has finished

# Get the electric field data
e_solution = sim.get_dft_array(dft_obj, mp.Ey, 0)

# Remove the 2 extra num samples from all axes
e_solution_source = e_solution_source[1:-1, 1:-1, 1:-1]
e_solution = e_solution[1:-1, 1:-1, 1:-1]

assert e_solution_source.shape == e_solution.shape

e_solution = e_solution - e_solution_source
# e_solution *= 1j

# Load analytical solution
e_analytical = loadmat('mie_sphere_theory_r1.mat')['E_theory']
print(f"e_analytical shape: {e_analytical.shape}")
e_analytical = np.moveaxis(e_analytical, -1, 0)  # Move the first axis to the last position to match the shape of E_scattered
print(f"e_analytical shape after moveaxis: {e_analytical.shape}")
e_analytical = e_analytical[(1, 0, 2), ...]  # x and y polarization are switched in MATLAB
print(f"e_analytical shape: {e_analytical.shape}")

print('####################')
print(f"e_analytical shape: \t {e_analytical.shape} \t dtype: {e_analytical.dtype}")
print(f"e_solution shape: \t {e_solution.shape} \t dtype: {e_solution.dtype}")
print('####################')

# Calculate the relative error
if e_solution.shape == e_analytical.shape:
    re = relative_error(e_solution, e_analytical)
    print(f"Relative error: {re:.2e}")

#%%
# Plotting the results
plt.figure(dpi=150, figsize=(8, 6))

ax0 = plt.subplot(221)
plt.imshow(e_analytical[1, ..., e_analytical.shape[3]//2].T.real, cmap='inferno', extent=[0, e_analytical.shape[1]/5, 0, e_analytical.shape[2]/5])
plt.title('Analytical solution')
ax0.set_xticklabels([])
plt.ylabel('y [$\\mu$m]')
plt.colorbar(fraction=0.031, pad=0.04)

ax1 = plt.subplot(222)
plt.imshow(e_analytical[1, ..., e_analytical.shape[3]//2].T.imag, cmap='inferno', extent=[0, e_analytical.shape[1]/5, 0, e_analytical.shape[2]/5])
plt.title('Analytical solution (imaginary part)')
ax1.set_xticklabels([])
ax1.set_yticklabels([])
plt.colorbar(fraction=0.031, pad=0.04)

plt.subplot(223)
plt.imshow(e_solution[..., e_solution.shape[2]//2].T.real, cmap='inferno', extent=[0, e_solution.shape[0]/resolution, 0, e_solution.shape[1]/resolution])
plt.title('Numerical solution')
plt.xlabel('x  [$\\mu$m]')
plt.ylabel('y [$\\mu$m]')
plt.colorbar(fraction=0.031, pad=0.04)

ax3 = plt.subplot(224)
plt.imshow(e_solution[..., e_solution.shape[2]//2].T.imag, cmap='inferno', extent=[0, e_solution.shape[0]/resolution, 0, e_solution.shape[1]/resolution])
plt.title('Numerical solution (imaginary part)')
ax3.set_yticklabels([])
plt.xlabel('x  [$\\mu$m]')
plt.colorbar(fraction=0.031, pad=0.04)

plt.tight_layout()
plt.show()
