"""
Plane wave in homogeneous medium
================================
A common script to simulate propagation of a plane wave in a 
homogeneous medium using WaveSim, MacroMax and Meep.
"""

import sys
import meep as mp
import numpy as np
# from wavesim.utilities.create_source import plane_wave

sys.path.append(".")
from wavesim_compare.simulate_all import simulate_all
from wavesim_compare.utilities.plotting import plot_computed


# Parameters
wavelength = 1  # wavelength in micrometer (μm)
pixel_size = wavelength / 8  # pixel size in micrometer (μm)

# Medium/Structure/Permittivity
sim_size = (5, 5)  # size of simulation domain in x direction in micrometer (μm)
n_size = (*(int(s / pixel_size) for s in sim_size), 1)  # We want to set up a 1D simulation, so y and z are 1.
permittivity = np.ones(n_size, dtype=np.complex64)  # permittivity (refractive index squared) of 1

# # Source
# # Create a plane wave source with incident angles theta and phi
# source_values, source_position = plane_wave(
#     shape=(sim_size[1]),  # source shape in micrometer (μm)
#     origin='topleft',  # source position is defined with respect to this origin
#     position=[0, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
#     source_plane='y',  # The string is always sorted by alphabetical order, so 'xz' and 'zx' are both recognized as 'xz'.
#     pixel_size=pixel_size,
#     amplitude=1,
#     # theta=np.pi / 4,  # angle of incidence of the source with respect to the source axis in radians
#     # phi=np.pi / 6,  # angle of incidence of the source in the plane orthogonal to the source axis in radians
#     wavelength=wavelength,  # wavelength must be defined for angled source, i.e. when theta or phi is not None
# )

# Simulate
u, iterations, sim_time = simulate_all(
    # solver='wavesim', periodic=(False, False, True),  # Periodic boundary conditions in the z direction
    # solver='macromax',
    solver='meep', force_complex_fields=True, force_all_components=True, k_point=mp.Vector3(), kz_2d="complex",  # required for the frequency-domain solver
    permittivity=permittivity, 
    # sources=[ (source_values, source_position) ], 
    sources=('plane_wave', sim_size[1]), 
    wavelength=wavelength, 
    pixel_size=pixel_size, 
    boundary_width=5.,  # Boundary width in micrometer (μm)
)
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
# print(f"(Residual norm {residual_norm:.2e})")

# Plot the results
plot_computed(u=u, pixel_size=pixel_size, normalize_u=False)
