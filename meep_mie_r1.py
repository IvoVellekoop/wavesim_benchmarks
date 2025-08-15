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
# Import that source and inject here instead as custom source?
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
dft_obj = sim.add_dft_fields([mp.Ex, mp.Ez], [center_frequency], where=nonpml_vol)

# Run Meep
sim.run(until_after_sources = 10)  # Runs for 10 "meep units" after source has finished

# Get the electric field data
e_solution_source_x = sim.get_dft_array(dft_obj, mp.Ex, 0)
e_solution_source_z = sim.get_dft_array(dft_obj, mp.Ez, 0)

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
dft_obj = sim.add_dft_fields([mp.Ex, mp.Ez], [center_frequency], where=nonpml_vol)

# Run the simulation
sim.run(until_after_sources = 10)  # Runs for 10 "meep units" after source has finished

# Get the electric field data
e_solution_x = sim.get_dft_array(dft_obj, mp.Ex, 0)
e_solution_z = sim.get_dft_array(dft_obj, mp.Ez, 0)

# Remove the 2 extra num samples from all axes
e_solution_source_x = e_solution_source_x[1:-1, 1:-1, 1:-1]
e_solution_source_z = e_solution_source_z[1:-1, 1:-1, 1:-1]
e_solution_x = e_solution_x[1:-1, 1:-1, 1:-1]
e_solution_z = e_solution_z[1:-1, 1:-1, 1:-1]

assert e_solution_source_x.shape == e_solution_x.shape
assert e_solution_source_z.shape == e_solution_z.shape

e_solution_x = e_solution_x - e_solution_source_x
e_solution_z = e_solution_z - e_solution_source_z

# Load analytical solution
E_theory = loadmat('mie_sphere_theory_r1.mat')['E_theory']
print(f"E_theory shape: {E_theory.shape}")
E_theory = np.moveaxis(E_theory, -1, 0)  # Move the first axis to the last position to match the shape of E_scattered
print(f"E_theory shape after moveaxis: {E_theory.shape}")
E_theory = E_theory[(1, 0, 2), ...]  # x and y polarization are switched in MATLAB
print(f"E_theory shape: {E_theory.shape}")

print('####################')
print(f"E_theory shape: \t {E_theory.shape} \t dtype: {E_theory.dtype}")
print(f"e_solution_x shape: \t {e_solution_x.shape} \t dtype: {e_solution_x.dtype}")
print(f"e_solution_z shape: \t {e_solution_z.shape} \t dtype: {e_solution_z.dtype}")
print('####################')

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

extent_ = [0, e_solution_x.shape[2]/resolution, 0, e_solution_x.shape[0]/resolution]

plt.subplot(223)
plt.imshow(np.abs(e_solution_x[:, e_solution_x.shape[2]//2, :]), cmap=cmap, extent=extent_)
plt.title('x-polarization (Macromax)')
plt.xlabel('z [$\\mu$m]')
plt.ylabel('x [$\\mu$m]')
plt.colorbar(fraction=0.031, pad=0.04)

ax3 = plt.subplot(224)
plt.imshow(np.abs(e_solution_z[:, e_solution_x.shape[2]//2, :]), cmap=cmap, extent=extent_)
plt.title('z-polarization (Macromax)')
ax3.set_yticklabels([])
plt.xlabel('z [$\\mu$m]')
plt.colorbar(fraction=0.031, pad=0.04)

plt.tight_layout()
plt.show()
