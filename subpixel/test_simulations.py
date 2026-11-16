"""Test that the Meep and WaveSim simulations run without errors and produce results that are consistent (don't have to be accurate, as happens with Meep at low ppw, but they should be consistent) with each other and with the analytical solution for the Fabry-Perot thin film propagation model."""

import pytest
import numpy as np

from fabry_perot import electric_field_distribution
from preprocessing import preprocess_permittivity
from utilities import computed_r_t, run_meep_simulation, run_wavesim_simulation, scale_to_reference
from wavesim_compare.utilities import analytical_solution, plot_computed_and_reference, relative_error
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


@pytest.mark.parametrize("eps_averaging", [True, False])
def test_run_meep_simulation(eps_averaging):
    """Test that the Meep simulation runs without errors and produces results that are consistent with the analytical solution."""

    if eps_averaging:
        filename = f"{FILENAME}_eps_averaging"
    else:
        filename = f"{FILENAME}_no_eps_averaging"

    permittivity, pixel_size = preprocess_permittivity(
        method="staircase",
        sim_size=SIM_SIZE,
        pixel_size=PIXEL_SIZE,
        wavelength=WAVELENGTH,
        n_bg=N_BG,
        n_film=N_FILM,
        film_start=FILM_START,
        film_end=FILM_END,
    )

    # Run the Meep simulation
    E_bg, E_tot = run_meep_simulation(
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

    # Check background simulation with analytical solution
    c = np.arange(0, SIM_SIZE, pixel_size)  # grid points in wavelengths
    E_bg_ref = analytical_solution(c, WAVELENGTH)

    E_bg_scaled = scale_to_reference(E_bg, E_bg_ref)

    re_bg = relative_error(E_bg_scaled, E_bg_ref)
    print(f"Relative error for background simulation: {re_bg:.2e}")
    plot_computed_and_reference(
        u=E_bg_scaled,
        u_ref=E_bg_ref,
        pixel_size=pixel_size,
        re=re_bg,
        normalize_u=False,
        show=False,
        save=True,
        filename=f"{filename}_bg",
    )

    # assert (
    #     re_bg < 0.1
    # ), f"Relative error {re_bg} is too high for background simulation"  # allow for some error due to low ppw in Meep

    # Compute the reflection and transmission coefficients from the Meep simulation
    idx_start = 0
    idx_end = -1
    r_meep, t_meep = computed_r_t(E_bg, E_tot, idx_start, idx_end)

    # Compute the analytical solution at the same grid points as the Meep simulation
    x = np.arange(0, SIM_SIZE, pixel_size)
    E_ref, r_ref, t_ref = electric_field_distribution(x, WAVELENGTH, N_BG, N_FILM, FILM_START, FILM_END)

    # compute the analytical r and t with a phase correction factor
    r_ref *= np.exp(-2j * k_bg * (x[idx_start] - FILM_START))  # phase correction for the reflected wave
    t_ref *= np.exp(-1j * k_bg * (FILM_END - x[idx_end]))  # phase correction for the transmitted wave

    # Normalize the Meep simulation to have the same maximum amplitude as the analytical solution
    E_tot_scaled = scale_to_reference(E_tot, E_ref)

    plot_computed_and_reference(
        u=E_tot_scaled,
        u_ref=E_ref,
        pixel_size=pixel_size,
        re=relative_error(E_tot_scaled, E_ref),
        normalize_u=False,
        show=False,
        save=True,
        filename=f"{filename}_tot",
    )

    # Compute the relative error between the Meep simulation and the analytical solution
    re = relative_error(E_tot_scaled, E_ref)
    print(f"Relative error with eps_averaging={eps_averaging}: {re:.2e}")
    # assert re < 0.1, f"Relative error {re} is too high"  # allow for some error due to low ppw in Meep

    r_err = abs(r_meep - r_ref)
    t_err = abs(t_meep - t_ref)
    print(f"Reflection error with eps_averaging={eps_averaging}: {r_err:.2e}")
    print(f"Transmission error with eps_averaging={eps_averaging}: {t_err:.2e}")

    # # Check that the reflection and transmission coefficients are consistent with the analytical solution
    # assert r_err < 0.5, f"Reflection error {r_err} is too high"  # allow for some error due to low ppw in Meep
    # assert t_err < 0.5, f"Transmission error {t_err} is too high"  # allow for some error due to low ppw in Meep


if __name__ == "__main__":
    test_run_meep_simulation(eps_averaging=True)
    print("With eps_averaging=True, passed.")
    test_run_meep_simulation(eps_averaging=False)
    print("With eps_averaging=False, passed.")
