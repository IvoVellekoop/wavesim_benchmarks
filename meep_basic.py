import meep as mp

cell = mp.Vector3(16, 8, 0)  # 2D simulation, length in μm

# waveguide
geometry = [mp.Block(size=mp.Vector3(mp.inf, 1, mp.inf),  # Block is a parallelepiped and infinite in x and z
                     center=mp.Vector3(),  # centered at (0,0) which is the center of the cell
                     material=mp.Medium(epsilon=12))]  # default_material is air by default (epsilon=1)

# point source
sources = [mp.Source(mp.ContinuousSource(frequency=0.15),
                     component=mp.Ez,  # electric field component
                     center=mp.Vector3(-7, 0))]  # point source at (-7,0), one μm from the left edge of the cell
# ContinuousSource: a fixed-frequency sinusoid exp(−iωt) that by default is turned on at t=0

# frequency in units of 1/vacuum wavelength. 
# Thus, 0.15 corresponds to 1/0.15=6.67 μm, or a wavelength of about 2 μm in the ε=12 material
# Thus, waveguide is half a wavelength wide and single mode.

# boundary layer
pml_layers = [mp.PML(1.0)]  # 1 μm thick PML on all sides of the cell, on the inside of the cell

resolution = 10  # pixels per μm

sim = mp.Simulation(cell_size=cell,
                    boundary_layers=pml_layers,
                    geometry=geometry,
                    sources=sources,
                    resolution=resolution)

sim.run(until=200)  # run for 200 time steps


# Analyze and visualize the fields
import numpy as np
import matplotlib.pyplot as plt

eps_data = sim.get_array(center=mp.Vector3(), size=cell, component=mp.Dielectric)
plt.figure()
plt.imshow(eps_data.transpose(), interpolation='spline36', cmap='binary')
plt.axis('off')
plt.show()

ez_data = sim.get_array(center=mp.Vector3(), size=cell, component=mp.Ez)
plt.figure()
plt.imshow(eps_data.transpose(), interpolation='spline36', cmap='binary')
plt.imshow(ez_data.transpose(), interpolation='spline36', cmap='RdBu', alpha=0.9)
plt.axis('off')
plt.show()