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
import matplotlib.pyplot as plt

from fabry_perot import electric_field_distribution
from preprocessing import preprocess_permittivity
from utilities import computed_r_t, run_wavesim_simulation, scale_to_reference
from wavesim_compare.utilities import relative_error

plot_field = False  # set to True to plot the electric field distribution and the difference between the WaveSim simulation and the analytical solution

# define common simulation parameters
sim_size = 100  # size of the simulation domain in wavelengths
wavelength = 0.5  # wavelength of light in vacuum
n_bg = 1.0  # refractive index of the background medium
n_film = 1.5  # refractive index of the thin film
film_start = 40.312
film_end = 45.587
film_thickness = film_end - film_start  # thickness of the thin film

ppw = 4
assert ppw >= 2 * np.max(
    np.abs([n_bg, n_film])
), "ppw must be at least 2 times the maximum refractive index to satisfy the Nyquist criterion"
print(f"ppw: {ppw}")
pixel_size = wavelength / ppw  # pixel size in wavelengths

# sim_size = 5.0
# wavelength = 1.0
# pixel_size = 0.25
# n_bg = 1.0
# n_film = 1.5
# film_start = 2.125
# film_end = 3.75

x = np.arange(0, sim_size, pixel_size)  # grid points in wavelengths

# analytical solution
E_analytical, r_analytical, t_analytical = electric_field_distribution(
    x, wavelength, n_bg, n_film, film_start, film_end
)

methods = ["staircase", "subpixel_average", "high_resolution"]
# have a label for each method for plotting
labels = ["Default", "Average", "High Resolution"]

E_simulations = {}
r_computed = {}
t_computed = {}
for method in methods:
    # Preprocess the permittivity
    permittivity, pixel_size_h = preprocess_permittivity(
        method, sim_size, pixel_size, wavelength, n_bg, n_film, film_start, film_end
    )

    # For the high resolution method, we need to rerun the analytical solution
    if pixel_size_h != pixel_size:
        x_h = np.arange(0, sim_size, pixel_size_h)  # update grid points in wavelengths
        E_analytical_h, r_analytical_h, t_analytical_h = electric_field_distribution(
            x_h, wavelength, n_bg, n_film, film_start, film_end
        )
    if method == "high_resolution":
        pixel_size_to_use = pixel_size_h
    else:
        pixel_size_to_use = pixel_size

    print(f"Method: {method}, pixel size: {pixel_size_to_use:.4f}, number of grid points: {len(permittivity)}")

    # Run the WaveSim simulation
    E_bg, E_film = run_wavesim_simulation(
        sim_size, wavelength, pixel_size_to_use, refractive_index_medium1=n_bg, permittivity=permittivity
    )

    E_simulations[method] = (E_bg, E_film)
    idx_start = 0
    idx_end = -1
    r_computed[method], t_computed[method] = computed_r_t(E_bg, E_film, idx_start, idx_end)
    print("-" * 100)

# compute the analytical r and t with a phase correction factor
k_bg = 2 * np.pi * n_bg / wavelength  # wavenumber in the background medium
k_film = 2 * np.pi * n_film / wavelength  # wavenumber in the thin film

r_analytical *= np.exp(-2j * k_bg * (x[idx_start] - film_start))  # phase correction for the reflected wave
t_analytical *= np.exp(-1j * k_bg * (film_end - x[idx_end]))  # phase correction for the transmitted wave

if "high_resolution" in methods:
    r_analytical_h *= np.exp(-2j * k_bg * (x_h[idx_start] - film_start))  # phase correction for the reflected wave
    t_analytical_h *= np.exp(-1j * k_bg * (film_end - x_h[idx_end]))  # phase correction for the transmitted wave

# Compare the analytical solution(s) with the WaveSim simulations and plot


# Plot
if plot_field:
    plt.subplots(figsize=(15, 7), nrows=3, ncols=1, sharey=True, sharex=True, constrained_layout=True, dpi=300)

    ax0 = plt.subplot(311)
    ax0.plot(x, np.real(E_analytical), label="Analytical", linestyle="--", color="black")
    if "high_resolution" in methods:
        ax0.plot(x_h, np.real(E_analytical_h), label="Analytical", linestyle="--", color="black")
    ax0.set_title("Real")
    ax0.set_ylabel("Electric Field")

    ax1 = plt.subplot(312)
    ax1.plot(x, np.imag(E_analytical), label="Analytical", linestyle="--", color="black")
    if "high_resolution" in methods:
        ax1.plot(x_h, np.imag(E_analytical_h), label="Analytical", linestyle="--", color="black")
    ax1.set_title("Imaginary")
    ax1.set_ylabel("Electric Field")

    ax2 = plt.subplot(313)
    ax2.set_xlabel("Position (voxels)")
    ax2.set_ylabel("Electric Field")
    ax2.set_title("Difference (WaveSim - Analytical)")

print(f"Method  \t Relative error \t r error \t t error")
for method in methods:
    E_bg, E_film = E_simulations[method]
    if method == "high_resolution":
        E_analytical_to_compare = E_analytical_h
        r_analytical_to_compare = r_analytical_h
        t_analytical_to_compare = t_analytical_h
    else:
        E_analytical_to_compare = E_analytical
        r_analytical_to_compare = r_analytical
        t_analytical_to_compare = t_analytical

    # Normalize the WaveSim simulation to have the same maximum amplitude as the analytical solution
    E_film_scaled = scale_to_reference(E_film, E_analytical_to_compare)
    re = relative_error(E_film_scaled, E_analytical_to_compare)
    print(
        f"{method}, \t {re:.2e}, \t {np.abs(r_computed[method] - r_analytical_to_compare):.2e}, \t {np.abs(t_computed[method] - t_analytical_to_compare):.2e}"
    )

    if plot_field:
        label = labels[methods.index(method)]

        if method == "high_resolution":
            ax0.plot(x_h, np.real(E_film_scaled), label=f"{label}")
            ax1.plot(x_h, np.imag(E_film_scaled), label=f"{label}")
            ax2.plot(x_h, np.real(E_film_scaled - E_analytical_to_compare), label=f"{label} (RE: {re:.2e})")
        else:
            ax0.plot(x, np.real(E_film_scaled), label=f"{label}")
            ax1.plot(x, np.imag(E_film_scaled), label=f"{label}")
            ax2.plot(x, np.real(E_film_scaled - E_analytical_to_compare), label=f"{label} (RE: {re:.2e})")

if plot_field:
    for ax in [ax0, ax1, ax2]:
        ax.legend()
        ax.grid()
    figname = "logs/subpixel_comparison"
    plt.savefig(f"{figname}.png", bbox_inches="tight", pad_inches=0.03, dpi=300)
    plt.savefig(f"{figname}.pdf", bbox_inches="tight", pad_inches=0.03, dpi=300)
    plt.close()
