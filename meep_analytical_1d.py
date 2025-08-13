"""
Meep analytical 1d (frequency domain)
=====================================
Test to compare Meep's frequency domain solver with the analytical 
solution for the propagation of a point source through a 1D 
homogeneous medium.

Does not work yet. Error of some factor and extra samples in solution.
"""

import meep as mp
import numpy as np
import matplotlib.pyplot as plt
from ufl import j

from wavesim_compare.utilities import analytical_solution, relative_error

num_samples = 500  # Number of samples in the grid
wavelength = 1  # Wavelength in μm
resolution = 20  # Grid resolution in pixels per distance unit
source_position = num_samples // 2  # Source position in the grid

# Compute the analytical solution
c = wavelength/resolution * np.arange(num_samples)
c = c - c[source_position]
e_analytical = analytical_solution(c, wavelength)

dpml = 10  # Thickness of the PML layer in μm
pml_layers = [mp.PML(dpml)]

sx = num_samples / resolution + 2 * dpml  # Size of the cell in x
print('sx:', sx)

cell_size = mp.Vector3(0, 0, sx)  # 1D simulation, length in μm
# In Meep, a 1d cell is defined along the z direction (https://meep.readthedocs.io/en/latest/Python_Tutorials/Basics/#angular-reflectance-spectrum-of-a-planar-interface)
print(f"Cell size: {cell_size}")

nonpml_vol = mp.Volume(
    center=mp.Vector3(),
    size=mp.Vector3(0, 0, sx - 2 * dpml)  # Volume excluding PML
)

sources = [
    mp.Source(
        mp.ContinuousSource(frequency=1 / wavelength),  # frequency in 1/μm
        component=mp.Ex,  # electric field component
        center=mp.Vector3(),
    )
]

sim = mp.Simulation(
    cell_size=cell_size,
    geometry=[],  # No geometry in 1D simulation
    sources=sources,
    resolution=resolution,  # grid resolution in pixels per distance unit
    force_complex_fields=True,  # required for the frequency-domain solver
    boundary_layers=pml_layers,
    dimensions=1  # force 1D
)

sim.init_sim()
sim.solve_cw()

# Get the electric field data
e_solution = sim.get_array(vol=nonpml_vol, component=mp.Ex)

# # The numerical solution needs the following tweaks to somewhat match the analytic solution
# # 1. Removing two indics (e_solution is always two indices longer for some reason),
# # in the middle (don't understand why this is needed, but there is a dip around the middle),
# # which are differe for the real and imaginary part (as below)
# mid = e_solution.shape[0]//2
# e_real = e_solution.real
# e_imag = e_solution.imag
# e_real = np.delete(e_real, [mid - 1, mid])
# e_imag = np.delete(e_imag, [mid, mid + 1])
# e_solution = e_real + e_imag*1j

# # The factor below gives the best match with the analytical solution
# e_solution *= (-1j * 1e-2 * 0.78)

print('--------------------')
print(f"e_analytical shape: {e_analytical.shape}")
print(f"e_analytical dtype: {e_analytical.dtype}")

print(f"e_solution shape: {e_solution.shape}")  # Should be (num_samples,), but is (num_samples+2, 1)
print(f"e_solution dtype: {e_solution.dtype}")

# # Calculate the relative error
# re = relative_error(e_solution, e_analytical)
# print(f"Relative error: {re:.2e}")

# Plot the results
plt.figure(dpi=120, figsize=(12, 7))

ax0 = plt.subplot(221)
plt.plot(e_analytical.real)
plt.title('Analytical solution (real part)')
ax0.set_xticklabels([])
plt.grid()

ax1 = plt.subplot(222)
plt.plot(e_analytical.imag)
plt.title('Analytical solution (imaginary part)')
ax1.set_xticklabels([])
plt.grid()

plt.subplot(223)
plt.plot(e_solution.real)
plt.title('Meep solution (real part)')
plt.xlabel('x')
plt.grid()

ax3 = plt.subplot(224)
plt.plot(e_solution.imag)
plt.title('Meep solution (imaginary part)')
plt.xlabel('x')
plt.grid()

# plt.suptitle(f'Relative error: {re:.2e}')
plt.tight_layout()
plt.show()
