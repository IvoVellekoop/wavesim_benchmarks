import sys
import gdstk
import numpy as np
sys.path.append('.')

from wavesim_compare.utilities import svmodes
from wavesim.simulate import simulate

#%%
gds_file = 'examples/mode_converter.gds'
lib1 = gdstk.read_gds(gds_file)

cells = {c.name: c for c in lib1.cells}
# print(cells)  # 'mode_converter_gap0p15_length20' 'bend_euler_s_angle45' 'bend_euler_angle45'

p1 = lib1.cells[0].get_polygons()
grid_size = (761, 7000)  # Define the resolution of the voxel grid
bounds = (-25, 45, -0.6, 7.00815209)  # Define the bounds of the grid (xmin, xmax, ymin, ymax)

# Extract all polygons
polygons = []
for polygon in p1:
    polygons.append(polygon)

# Create a voxel grid
rows, cols = grid_size
xmin, xmax, ymin, ymax = bounds
voxel_grid = np.zeros((rows, cols), dtype=bool)

# Define the grid points
x_coords = np.linspace(xmin, xmax, cols)
y_coords = np.linspace(ymin, ymax, rows)

# Check if each grid point is inside any polygon
for i, y in enumerate(y_coords):
    for j, x in enumerate(x_coords):
        point = (x, y)
        for polygon in polygons:
            if polygon.contain(point):
                voxel_grid[i, j] = True
                break

voxel_grid = voxel_grid.T  # Transpose to match (x, y) indexing
print("Voxel grid shape:", voxel_grid.shape)  # (7000, 761)

# # check 1um waveguide thickness, so 100 pixels here (sampling 10 nm)
# inset = voxel_grid[voxel_grid.shape[0]//2, :115]
# print(np.count_nonzero(inset))

# # check that gap is 150 nm, so 15 pixels here (sampling 10 nm)
# inset = voxel_grid[voxel_grid.shape[0]//2, 100:130]
# print(np.count_nonzero(inset==0))

# # check 500nm waveguide thickness, so 50 pixels here (sampling 10 nm)
# inset = voxel_grid[voxel_grid.shape[0]//2, 115:200]
# print(np.count_nonzero(inset))

# exit(0)
# Visualize the voxel grid (optional)
import matplotlib.pyplot as plt
plt.imshow(voxel_grid.T, cmap="gray", origin="lower", extent=bounds)# extent=[0, bounds[1]-bounds[0], bounds[3]-bounds[2], 0])
# plt.imshow(inset.T, cmap="gray", origin="lower")#, extent=bounds)
# plt.colorbar(fraction=0.046, pad=0.04)
plt.xlabel('x  [$\\mu$m]')
plt.ylabel('y  [$\\mu$m]')
# plt.title("Voxelized GDS")
plt.title("Mode converter")
plt.savefig(f'examples/mode_converter.png', bbox_inches='tight', pad_inches=0.03, dpi=300)
plt.close('all')
# plt.show()

#%% Generate mode source

wavelength = 1.55
n_si = 3.4792 + 1.3492e-9*1j
n_sio2 = 1.4440
guess = n_si
nmodes = 1
pixel_size =  0.1  # res. Pixel resolution in micrometers (sampling step)

mode_profiles_n, neffs_n = svmodes(
    wavelength, 
    guess, 
    nmodes, 
    dx=pixel_size,
    dy=pixel_size, 
    eps=n_profile**2,
    field='EY'  # 'EX' for TM mode, 'EY' for TE mode, or 'scalar'
)

