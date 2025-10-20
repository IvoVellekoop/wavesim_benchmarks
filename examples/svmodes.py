import sys
import numpy as np
from time import time
from scipy.io import loadmat
import matplotlib.pyplot as plt

sys.path.append('.')
from wavesim.simulate import simulate
from wavesim_compare.utilities import relative_error, svmodes
from wavesim_compare.utilities.plotting import plot_computed, plot_waveguide_subfigs


def simulation_callback(domain, iteration, x, residual_norm, **kwargs):
    """
    Callback function to log simulation progress and control loop execution.

    Args:
        domain: The simulation domain.
        iteration (int): The current iteration number.
        x: The current solution vector.
        residual_norm (float): The residual norm at the current iteration.
        **kwargs: Additional arguments passed to the callback.

    Returns:
        bool: True to continue the loop, False to stop.
    """
    if iteration % 10 == 0:
        print(f"Iteration {iteration}: Residual Norm = {residual_norm:.2e}")

    return True


#%% Define parameters and generate mode_profile based on waveguide
wavelength = 1.55 # lambda (um)
n_mat = 1.5  # Refractive index of the core (waveguide)
n_background = 1.  # Refractive index of the cladding/background
pixel_size =  0.1  # res. Pixel resolution in micrometers (sampling step)

boundary_width = 3 * int(wavelength / pixel_size)  # Set number of pixels for boundaries (relative to wavelength)
boundary_width = int(np.round(boundary_width * n_mat))  # Update Num_pix scaling to refractive index

sim_size = np.array([5, 4, 20])
n_size = np.round(sim_size / pixel_size).astype(int)
mx, my = np.round(n_size[:2] * 0.5)

w_um  = 1.5  # Waveguide width (in micrometers)
h_um = 1.5  # Waveguide height (in micrometers)

w_px = int(np.round(w_um / pixel_size))  # Waveguide width in pixels
he_px = int(np.round(h_um / pixel_size))  # Waveguide height in pixels

# Initialize the 3D refractive index map (all zeros initially)
n = np.zeros(n_size)

# Calculate the waveguide region indices (centered)
x1 = int(mx - w_px * 0.5)
x2 = x1 + w_px + 1  # to match matlab indexing
y1 = int(my - he_px * 0.5)
y2 = y1 + he_px + 1  # to match matlab indexing

# Set the waveguide (core) region to '1', rest remains '0'
n[x1:x2, y1:y2, :] = 1

# Convert the binary mask to actual refractive index values
# Core region (1) gets n_mat, cladding (0) gets n_env
n = (n_mat - n_background) * n + n_background

if pixel_size <= wavelength / (2 * n_mat):
    print('Parameters acceptable')
else:
    raise ValueError('Reduce pixel resolution')

# Extract the refractive index profile at the input plane (z=1)
n_profile = np.squeeze(n[:, :, 0])  # 2D slice at z=1

guess = n_mat  # Initial guess for effective indexnmodes
nmodes = 1  # Number of modes to compute (usually fundamental)
dx = pixel_size  # horizontal grid spacing
dy = pixel_size  # vertical grid spacing
# permittivity = np.zeros()   # eps. index mesh (= n^2(x,y))
boundary = '0000'  # 4 letter string specifying boundary conditions to be applied at the N, S, E, W edges of the computation window. '0' - field is zero immediately outside of the boundary.
pol = 0  # polarization axis (0 for x, 1 for y, 2 for z)
field = 'EX' if pol == 0 else 'EY'  # 'EX' for TM mode, 'EY' for TE mode, or 'scalar'

mode_profiles_n, neffs_n = svmodes(
    wavelength, 
    guess, 
    nmodes, 
    dx=pixel_size,
    dy=pixel_size, 
    eps=n_profile**2,
    field=field
)

neff = neffs_n[0,0]
mode_profile = mode_profiles_n[..., 0]
print(f'Computed effective index neff = {neff:.4f}')
print(mode_profile.shape)

#%% Just to compare for now. Remove later
# # Import MATLAB mode_profile and compare
# ref_mode_profile = loadmat('mode_profile.mat')['mode_profile']
# re = relative_error(mode_profile, ref_mode_profile)
# print(f'Relative error: {re:.4e}')

# # plt.subplot(121); plt.imshow(mode_profile.real); plt.colorbar()
# # plt.subplot(122); plt.imshow(ref_mode_profile); plt.colorbar()
# # plt.show()

# mode_profile = mode_profile / np.sqrt(np.sum(np.abs(mode_profile)**2, axis=(0,1)))
# # Import MATLAB mode_profile and compare
# ref_mode_profile = loadmat('mode_profile_normalized.mat')['mode_profile']
# re = relative_error(mode_profile, ref_mode_profile)
# print(f'Relative error: {re:.4e}')

#%% Simulate
start = time()
u, iterations, residual_norm = simulate(
    permittivity=n**2,
    sources=[(mode_profile[None, ..., None], (pol, 0, 0, 0))],
    wavelength=wavelength,
    pixel_size=pixel_size,
    boundary_width=5*wavelength,
    threshold=1.e-3,
    max_iterations=100,
    callback=simulation_callback
)
sim_time = time() - start

stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s (Residual norm {residual_norm:.2e})"
print(stats)

# Plot results
# plot_computed(u[0, ...], pixel_size=pixel_size, normalize_u=False)
# plot_computed(u[1, ...], pixel_size=pixel_size, normalize_u=False)

plot_waveguide_subfigs(u, pixel_size)
