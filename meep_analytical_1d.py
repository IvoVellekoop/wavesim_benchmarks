import meep as mp
import numpy as np
import matplotlib.pyplot as plt

from wavesim_compare.utilities import analytical_solution, relative_error

num_samples = 512  # Number of samples in the grid
wavelength = 1  # Wavelength in μm
resolution = 20  # Grid resolution in pixels per distance unit
source_position = num_samples // 2  # Source position in the grid

# Compute the analytical solution
c = wavelength/4 * np.arange(num_samples)
c = c - c[source_position]
e_analytical = analytical_solution(c, wavelength)

dpml = 2  # Thickness of the PML layer
pml_layers = [mp.PML(dpml)]

sx = num_samples / resolution + 2 * dpml  # Size of the cell in x

cell_size = mp.Vector3(sx)  # 1D simulation, length in μm
print(f"Cell size: {cell_size}")

nonpml_vol = mp.Volume(
    center=mp.Vector3(),
    size=mp.Vector3(sx - 2 * dpml)  # Volume excluding PML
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
)

sim.init_sim()
sim.solve_cw()

# Get the electric field data
e_solution = sim.get_array(vol=nonpml_vol, component=mp.Ex)
print(f"e_solution shape: {e_solution.shape}")  # Should be (num_samples,), but is (num_samples+2, 1)
print(f"e_solution dtype: {e_solution.dtype}")

# # Calculate the relative error
# re = relative_error(e_solution, e_analytical)
# print(f"Relative error: {re:.2e}")

# Plot the results
plt.figure(dpi=120, figsize=(12, 7))

ax0 = plt.subplot(221)
plt.plot(e_analytical.real)
plt.title('Analytical solution')
ax0.set_xticklabels([])
plt.grid()

ax1 = plt.subplot(222)
plt.plot(e_analytical.imag)
plt.title('Analytical solution (imaginary part)')
ax1.set_xticklabels([])
plt.grid()

plt.subplot(223)
plt.plot(e_solution.real)
plt.title('Numerical solution')
plt.xlabel('x')
plt.grid()

ax3 = plt.subplot(224)
plt.plot(e_solution.imag)
plt.title('Numerical solution (imaginary part)')
plt.xlabel('x')
plt.grid()

# plt.suptitle(f'Relative error: {re:.2e}')
plt.tight_layout()
plt.show()
