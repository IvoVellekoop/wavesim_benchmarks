"""
Compare different subpixel averaging strategies
===============================================
Compare the accuracy of different subpixel averaging strategies for the Fabry-Perot thin film propagation model against the analytical solution.
The analytical solution is computed at the same resolution as the other approaches to enable a direct comparison of the electric field. The reflection (r) and transmission (t) coefficients are independent of the resolution, but the electric field is not.
Approaches compared:
1. analytical solution
2. no preprocessing, current WaveSim approach (staircase?)
3. subpixel averaging (new WaveSimPro feature)
4. high resolution simulation (no preprocessing, but with a very high ppw to resolve the thin film)
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from fabry_perot import electric_field_distribution
from preprocessing import preprocess_permittivity
from utilities import computed_r_t, run_wavesim_simulation, scale_to_reference
from wavesim_compare.utilities import save_log, relative_error

# define common simulation parameters
sim_size = 100  # size of the simulation domain in wavelengths
wavelength = 0.5  # wavelength of light in vacuum
n_bg = 1.0  # refractive index of the background medium
n_film = 1.5  # refractive index of the thin film
film_start = 40.312
film_end = 45.587
film_thickness = film_end - film_start  # thickness of the thin film

# filename with path for saving logs
filename = f"logs/{time.strftime("%Y%m%d_%H%M%S")}"

# compute wavenumbers
k_bg = 2 * np.pi * n_bg / wavelength  # wavenumber in the background medium
k_film = 2 * np.pi * n_film / wavelength  # wavenumber in the thin film

# Run the high resolution simulation separately first. Also gives an idea about the ppw to go to
method_h = "high_resolution"
ppw = 4
assert ppw >= 2 * np.max(
    np.abs([n_bg, n_film])
), "ppw must be at least 2 times the maximum refractive index to satisfy the Nyquist criterion"
pixel_size = wavelength / ppw  # pixel size in wavelengths
# Preprocess the permittivity
permittivity_h, pixel_size_h = preprocess_permittivity(
    method_h, sim_size, pixel_size, wavelength, n_bg, n_film, film_start, film_end
)
ppw_h = int(wavelength / pixel_size_h)  # update ppw for the high resolution simulation

# For the high resolution method, we need to rerun the analytical solution
x_h = np.arange(0, sim_size, pixel_size_h)  # update grid points in wavelengths
E_ref_h, r_ref_h, t_ref_h = electric_field_distribution(x_h, wavelength, n_bg, n_film, film_start, film_end)

# Run the WaveSim simulation
E_bg_h, E_film_h = run_wavesim_simulation(sim_size, wavelength, pixel_size_h, n_bg, permittivity_h)

idx_start = 0
idx_end = -1
r_h, t_h = computed_r_t(E_bg_h, E_film_h, idx_start, idx_end)
print("-" * 100)

r_ref_h *= np.exp(-2j * k_bg * (x_h[idx_start] - film_start))  # phase correction for the reflected wave
t_ref_h *= np.exp(-1j * k_bg * (film_end - x_h[idx_end]))  # phase correction for the transmitted wave

# Normalize the WaveSim simulation to have the same maximum amplitude as the analytical solution
E_film_h_scaled = scale_to_reference(E_film_h, E_ref_h)
re_h = relative_error(E_film_h_scaled, E_ref_h)

log_data = f"method {method_h}; ppw {ppw_h}; RE {re_h:.2e}; r_error {np.abs(r_h - r_ref_h):.2e}; t_error {np.abs(t_h - t_ref_h):.2e}; r_ref {r_ref_h:.4f}; r {r_h:.4f}; t_ref {t_ref_h:.4f}; t {t_h:.4f}\n"
print(log_data)
save_log(f"{filename}_{method_h}_{ppw_h}.txt", log_data)

# Loop over methods and ppw values to compare the different preprocessing strategies
# methods = ["staircase", "subpixel_average"]
methods = ["bruggeman"]
ppw_range = np.concatenate(
    (np.arange(4, 11), np.arange(12, 21, 2), np.arange(25, 51, 5), np.arange(60, 101, 10), np.arange(150, 501, 50))
)  # range of ppw values to test
for ppw in ppw_range:
    print(f"ppw: {ppw}")
    pixel_size = wavelength / ppw  # pixel size in wavelengths

    x = np.arange(0, sim_size, pixel_size)  # grid points in wavelengths

    # analytical solution
    E_ref, r_ref, t_ref = electric_field_distribution(x, wavelength, n_bg, n_film, film_start, film_end)

    # compute the analytical r and t with a phase correction factor
    r_ref *= np.exp(-2j * k_bg * (x[idx_start] - film_start))  # phase correction for the reflected wave
    t_ref *= np.exp(-1j * k_bg * (film_end - x[idx_end]))  # phase correction for the transmitted wave

    for method in methods:
        # Preprocess the permittivity
        permittivity, _ = preprocess_permittivity(
            method, sim_size, pixel_size, wavelength, n_bg, n_film, film_start, film_end
        )

        # Run the WaveSim simulation
        E_bg, E_film = run_wavesim_simulation(
            sim_size, wavelength, pixel_size, refractive_index_medium1=n_bg, permittivity=permittivity
        )

        r_computed, t_computed = computed_r_t(E_bg, E_film, idx_start, idx_end)

        # Compare the analytical solution(s) with the WaveSim simulations

        # Normalize the WaveSim simulation to have the same maximum amplitude as the analytical solution
        E_film_scaled = scale_to_reference(E_film, E_ref)
        re = relative_error(E_film_scaled, E_ref)

        log_data = f"method {method}; ppw {ppw}; relative_error {re:.2e}; r_error {np.abs(r_computed - r_ref):.2e}; t_error {np.abs(t_computed - t_ref):.2e}; r_ref {r_ref:.4f}; r {r_computed:.4f}; t_ref {t_ref:.4f}; t {t_computed:.4f}\n"
        save_log(f"{filename}_{method}.txt", log_data)
