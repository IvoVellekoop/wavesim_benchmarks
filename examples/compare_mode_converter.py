"""
Mode converter
==============
A common script to simulate propagation through a mode converter using
WaveSim, MacroMax and Meep. The mode converter is from
https://gdsfactory.github.io/gdsfactory/index.html
"""

import sys
import gdstk
import numpy as np

# from trimesh.voxel.creation import voxelize

sys.path.append(".")
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver
from wavesim_compare.utilities.plotting import plot_computed
from wavesim_compare.utilities import svmodes  # , gds_to_stl

# Parameters
wavelength = 1.550  # wavelength in micrometer (μm)
boundary_width = 10  # boundary width in micrometer (μm)

# Load mode converter structure
# %%
gds_file = "examples/mode_converter.gds"
lib1 = gdstk.read_gds(gds_file)
top_cell = lib1.top_level()[0]
bounds = (-25, 45, -0.6, 7.00815209)  # Define the bounds of the grid (xmin, xmax, ymin, ymax) in micrometer (μm)

# grid_size = (761, 7000)  # Define the resolution of the voxel grid
# sx, sy = 1086, 52  # source x and y positions in voxels

grid_size = (76, 700)  # Define the resolution of the voxel grid
sx, sy = 109, 6  # source x and y positions in voxels

# grid_size = (152, 1400)  # Define the resolution of the voxel grid
# sx, sy = 218, 12  # source x and y positions in voxels

# Extract all polygons
polygons = []
for polygon in top_cell.get_polygons():
    polygons.append(polygon)

# Create a voxel grid
rows, cols = grid_size
xmin, xmax, ymin, ymax = bounds
permittivity = np.zeros((rows, cols), dtype=bool)

# Define the grid points
x_coords = np.linspace(xmin, xmax, cols)
y_coords = np.linspace(ymin, ymax, rows)

# Check if each grid point is inside any polygon
for i, y in enumerate(y_coords):
    for j, x in enumerate(x_coords):
        point = (x, y)
        for polygon in polygons:
            if polygon.contain(point):
                permittivity[i, j] = True
                break

# mesh = gds_to_stl(gds_file)
# permittivity = voxelize(mesh, pitch=.01)

permittivity = permittivity.T  # Transpose to match (x, y) indexing
permittivity = np.fliplr(permittivity)
pixel_size = (bounds[1] - bounds[0]) / permittivity.shape[0]  # 0.01 μm = 10 nm
# print(pixel_size)  # 0.1 μm = 100 nm

# extrude 2D shape to 3D by adding thickness axis
permittivity = np.repeat(
    permittivity[..., None], repeats=int(0.22 / pixel_size), axis=-1  # 0.22 μm = 220 nm thickness
).astype(np.complex64)

n_size = np.array(permittivity.shape)
sim_size = n_size * pixel_size

n_core = 3.4792  # Si, waveguide
n_cladding = 1.4457  # SiO2, cladding
permittivity[np.where(permittivity == 1)] = (n_core) ** 2
permittivity[np.where(permittivity == 0)] = (n_cladding) ** 2

source_values, neff = svmodes(
    wavelength=wavelength,
    guess=n_core,
    nmodes=1,
    dx=pixel_size,
    dy=pixel_size,
    eps=permittivity[sx, :sy, ...],
    field="TE",
)

neff = neff[0, 0]
source_values = source_values[..., 0]

source = Source(
    type="custom",
    position=[1, sx * pixel_size, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
    source_values=source_values,
    source_plane="yz",
)

# Loop solvers over pixel_sizes
# pixel_sizes = wavelength / np.array([3, 4, 10, 20])  # pixel sizes in micrometer (μm)
pixel_sizes = np.array([pixel_size])  # pixel sizes in micrometer (μm)
for pixel_size in pixel_sizes:
    print(f"pixel size: {pixel_size:.2f}")

    for solver in [WaveSimSolver, MacroMaxSolver, MeepSolver]:
        s = solver(
            medium="custom",
            sim_size=sim_size,
            wavelength=wavelength,
            pixel_size=pixel_size,
            boundary_width=boundary_width,
            refractive_index_medium1=n_cladding,  # background refractive index (here, cladding)
            refractive_index_medium2=n_core,  # structure refractive index (here, waveguide (core))
            permittivity=permittivity,
            periodic=(False, False, False),  # for WaveSim
        )

        u, iterations, sim_time = s.simulate(source)

        # Plot the results
        plot_computed(
            u=u,
            pixel_size=pixel_size,
            normalize_u=False,
            show=False,
            save=True,
            filename=f"logs/compare_mode_converter_pxl{pixel_size:.2f}_{s.name}",
        )

        plot_computed(
            u=u,
            pixel_size=pixel_size,
            normalize_u=False,
            log=True,
            show=False,
            save=True,
            filename=f"logs/compare_mode_converter_pxl{pixel_size:.2f}_{s.name}_log",
        )

        stats = f"Time {sim_time:2.2f} s; Iterations {iterations}"
        print(f"{stats}")

        # Save log
        data = f"Solver {s.name}; pixel size {pixel_size:.2f}; " + stats + "\n"
        with open("logs/log_compare_mode_converter.txt", "a") as file:
            file.write(data)
    print("-" * 100)
