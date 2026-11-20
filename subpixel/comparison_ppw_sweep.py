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

import numpy as np
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr

from fabry_perot import electric_field_distribution
from preprocessing import preprocess_permittivity
from utilities import computed_r_t, run_meep_simulation, run_wavesim_simulation, scale_to_reference
from wavesim_compare.utilities import save_log, relative_error
from sim_params import (
    FILENAME,
    SIM_SIZE,
    WAVELENGTH,
    PIXEL_SIZE,
    N_BG,
    N_FILM,
    FILM_START,
    FILM_END,
    k_bg,
)

idx_start = 0
idx_end = -1
ppw_h = 100

# # Run the high resolution simulation separately first. Also gives an idea about the ppw to go to
# method_h = "high_resolution"

# # Preprocess the permittivity
# permittivity_h, pixel_size_h = preprocess_permittivity(
#     method_h, SIM_SIZE, PIXEL_SIZE, WAVELENGTH, N_BG, N_FILM, FILM_START, FILM_END
# )
# ppw_h = int(WAVELENGTH / pixel_size_h)  # update ppw for the high resolution simulation
# x_h = np.arange(0, SIM_SIZE, pixel_size_h)  # update grid points in wavelengths

# # For the high resolution method, we need to rerun the analytical solution
# E_ref_h, r_ref_h, t_ref_h = electric_field_distribution(x_h, WAVELENGTH, N_BG, N_FILM, FILM_START, FILM_END)

# # Run the WaveSim simulation
# with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
#     E_bg_h, E_film_h = run_wavesim_simulation(SIM_SIZE, WAVELENGTH, pixel_size_h, N_BG, permittivity_h)

# r_h, t_h = computed_r_t(E_bg_h, E_film_h, idx_start, idx_end)

# r_ref_h *= np.exp(-2j * k_bg * (x_h[idx_start] - FILM_START))  # phase correction for the reflected wave
# t_ref_h *= np.exp(-1j * k_bg * (FILM_END - x_h[idx_end]))  # phase correction for the transmitted wave

# # Normalize the WaveSim simulation to have the same maximum amplitude as the analytical solution
# E_film_h_scaled = scale_to_reference(E_film_h, E_ref_h)
# re_h = relative_error(E_film_h_scaled, E_ref_h)

# log_data = f"method {method_h}; ppw {ppw_h}; RE {re_h:.2e}; r_error {np.abs(r_h - r_ref_h):.2e}; t_error {np.abs(t_h - t_ref_h):.2e}; r_ref {r_ref_h:.4f}; r {r_h:.4f}; t_ref {t_ref_h:.4f}; t {t_h:.4f}\n"
# save_log(f"{FILENAME}_{method_h}", log_data)

# ppw_range = np.concatenate(
#     (np.arange(4, 11), np.arange(12, 21, 2), np.arange(25, 51, 5), np.arange(60, 101, 10), np.arange(150, 501, 50))
# )  # range of ppw values to test

# # Loop over methods and ppw values to compare the different preprocessing strategies. The highest ppw value is determined by the high resolution simulation above.
methods = ["staircase", "subpixel_average", "bruggeman"]
meep_eps_averaging = [False, True]  # whether to use subpixel smoothing in Meep or not
ppw_tiers = [
    (10, 4, 11, 1),
    (20, 12, 21, 2),
    (50, 25, 51, 5),
    (100, 60, 101, 10),
    (200, 150, 201, 50),
    (500, 250, 501, 50),
]  # ppw tiers for the sweep. Each tuple is (max_ppw, start_ppw, stop_ppw, step_ppw)
tier_count = next((i + 1 for i, (limit, *_rest) in enumerate(ppw_tiers) if ppw_h <= limit), len(ppw_tiers))
ppw_ranges = [np.arange(start, stop, step) for _, start, stop, step in ppw_tiers[: tier_count - 1]]
_, start, stop, step = ppw_tiers[tier_count - 1]
ppw_ranges.append(np.arange(start, max(stop, ppw_h + 1), step))
ppw_range = np.concatenate(ppw_ranges)  # ppw values to test
for ppw in ppw_range:
    print(f"ppw: {ppw}", end="\r")
    pixel_size = WAVELENGTH / ppw  # pixel size in wavelengths

    x = np.arange(0, SIM_SIZE, pixel_size)  # grid points in wavelengths

    # analytical solution
    E_ref, r_ref, t_ref = electric_field_distribution(x, WAVELENGTH, N_BG, N_FILM, FILM_START, FILM_END)

    # compute the analytical r and t with a phase correction factor
    r_ref *= np.exp(-2j * k_bg * (x[idx_start] - FILM_START))  # phase correction for the reflected wave
    t_ref *= np.exp(-1j * k_bg * (FILM_END - x[idx_end]))  # phase correction for the transmitted wave

    for eps_averaging in meep_eps_averaging:
        # Preprocess the permittivity
        permittivity, _ = preprocess_permittivity(
            "staircase", SIM_SIZE, pixel_size, WAVELENGTH, N_BG, N_FILM, FILM_START, FILM_END
        )

        # Run the Meep simulation
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            E_bg_meep, E_tot_meep = run_meep_simulation(
                SIM_SIZE,
                WAVELENGTH,
                pixel_size,
                N_BG,
                N_FILM,
                permittivity,
                eps_averaging,
                FILM_START,
                FILM_END,
            )

        r_meep, t_meep = computed_r_t(E_bg_meep, E_tot_meep, idx_start, idx_end)

        # Compare the analytical solution(s) with the Meep simulations

        # Normalize the Meep simulation to have the same maximum amplitude as the analytical solution
        E_tot_meep_scaled = scale_to_reference(E_tot_meep, E_ref)
        re_meep = relative_error(E_tot_meep_scaled, E_ref)

        log_data = f"eps_averaging {eps_averaging}; ppw {ppw}; relative_error {re_meep:.2e}; r_error {np.abs(r_meep - r_ref):.2e}; t_error {np.abs(t_meep - t_ref):.2e}; r_ref {r_ref:.4f}; r {r_meep:.4f}; t_ref {t_ref:.4f}; t {t_meep:.4f}\n"
        save_log(f"{FILENAME}_meep_eps_averaging_{eps_averaging}", log_data)

    for method in methods:
        # Preprocess the permittivity
        permittivity, _ = preprocess_permittivity(
            method, SIM_SIZE, pixel_size, WAVELENGTH, N_BG, N_FILM, FILM_START, FILM_END
        )

        # Run the WaveSim simulation
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            E_bg, E_tot = run_wavesim_simulation(
                SIM_SIZE, WAVELENGTH, pixel_size, refractive_index_medium1=N_BG, permittivity=permittivity
            )

        r_computed, t_computed = computed_r_t(E_bg, E_tot, idx_start, idx_end)

        # Compare the analytical solution(s) with the WaveSim simulations

        # Normalize the WaveSim simulation to have the same maximum amplitude as the analytical solution
        E_tot_scaled = scale_to_reference(E_tot, E_ref)
        re = relative_error(E_tot_scaled, E_ref)

        log_data = f"method {method}; ppw {ppw}; relative_error {re:.2e}; r_error {np.abs(r_computed - r_ref):.2e}; t_error {np.abs(t_computed - t_ref):.2e}; r_ref {r_ref:.4f}; r {r_computed:.4f}; t_ref {t_ref:.4f}; t {t_computed:.4f}\n"
        save_log(f"{FILENAME}_{method}", log_data)
