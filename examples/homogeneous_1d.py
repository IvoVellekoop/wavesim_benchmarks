"""
Helmholtz 1D analytical test
============================
A common script to simulate 1D free-space propagation using all tools 
and compare with the analytical solution (or maybe even each other).
"""

import sys
import numpy as np
# from wavesim.utilities.create_source import point_source

sys.path.append(".")
from wavesim_compare.simulate_all import simulate_all
from wavesim_compare.utilities import analytical_solution, relative_error
from wavesim_compare.utilities.plotting import plot_computed_and_reference


# Parameters
wavelength = 1  # wavelength in micrometer (μm)
pixel_size = wavelength / 10  # pixel size in micrometer (μm)

# Medium/Structure/Permittivity
sim_size = 5  # size of simulation domain in x direction in micrometer (μm)
n_size = (int(sim_size / pixel_size), 1, 1)  # We want to set up a 1D simulation, so y and z are 1.
permittivity = np.ones(n_size, dtype=np.complex64)  # permittivity (refractive index squared) of 1

# # Source
# source_values, source_position = point_source(
#     position=[sim_size/2, 0, 0],  # source center position in the center of the domain in micrometer (μm)
#     pixel_size=pixel_size
# )
source_position = [sim_size/2, 0, 0]

# Simulate
u, iterations, sim_time = simulate_all(
    solver='wavesim', periodic=(False, True, True),  # Periodic boundary conditions in the y and z directions
    # solver='macromax',
    # solver='meep', force_complex_fields=True,  # required for the frequency-domain solver
    permittivity=permittivity, 
    # sources=[ (source_values, source_position) ], 
    sources = ('point_source', source_position),
    wavelength=wavelength, 
    pixel_size=pixel_size, 
    boundary_width=10,  # Boundary width in micrometer (μm)
)
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
# print(f"(Residual norm {residual_norm:.2e})")

# Compute the analytical solution
c = np.arange(0, sim_size, pixel_size)
c = c - c[int(source_position[0] / pixel_size)]
u_ref = analytical_solution(c, wavelength)

# Compute relative error with respect to the analytical solution
re = relative_error(u, u_ref)
print(f"Relative error with reference: {re:.2e}")

# Plot the results
plot_computed_and_reference(u, u_ref, pixel_size, re)

threshold = 1.0e-3
assert re < threshold, f"Relative error higher than {threshold}"
