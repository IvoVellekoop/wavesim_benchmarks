"""
Fabry-Perot thin film propagation model
=======================================
Analytical expression for 1D propagation through a medium with a thin film whose edges are such that they require either very high sampling to faithfully represent on a grid or some subpixel averaging or smoothing strategy. The analytical expression is derived from Fabry-Perot.
"""

import numpy as np


# define the analytical expression for the electric field distribution in the simulation domain
def electric_field_distribution(
    x: np.ndarray,
    wavelength: float,
    n_bg: float,
    n_film: float,
    film_start: float,
    film_end: float,
) -> tuple[np.ndarray, float, float]:
    """
    Calculate the electric field distribution, and reflection and transmission coefficients for a Fabry-Perot thin film propagation model. The reflection and transmission coefficients are calculated using the Fresnel equations and the boundary conditions at the interfaces of the thin film as follows:
    reflection coefficient (r) = (n_bg - n_film) / (n_bg + n_film)
    transmission coefficient (t) = 2 * n_bg / (n_bg + n_film)
    The electric field distribution is calculated using the reflection and transmission coefficients and the boundary conditions at the interfaces of the thin film. The electric field distribution is piecewise defined as follows:
    1. For x < film_start: E(x) = exp(i * k_bg * (x - film_start)) + r * exp(-i * k_bg * (x - film_start))
    2. For film_start <= x <= film_end: E(x) = A * exp(i * k_film * (x - film_start)) + B * exp(-i * k_film * (x - film_start)), where A and B are the amplitudes of the forward and backward propagating waves in the thin film, respectively, and are calculated using the boundary conditions at the interfaces of the thin film.
    3. For x > film_end: E(x) = t * exp(i * k_bg * (x - film_end))

    Args:
        x: Position along the simulation domain.
        wavelength: Wavelength of light in vacuum in micrometers.
        n_bg: Refractive index of the background medium.
        n_film: Refractive index of the thin film.
        film_start: Start position of the thin film.
        film_end: End position of the thin film.
    Returns:
        E: Electric field distribution in the simulation domain.
        r: Reflection coefficient.
        t: Transmission coefficient.
    """
    # Geomtery and Wavenumbers
    k_bg = 2 * np.pi * n_bg / wavelength  # wavenumber in the background medium
    k_film = 2 * np.pi * n_film / wavelength  # wavenumber in the thin film
    film_thickness = film_end - film_start  # thickness of the thin film
    delta = k_film * film_thickness  # phase shift due to the thin film

    # Fresnel coefficients at the interfaces
    r12 = (n_bg - n_film) / (n_bg + n_film)  # reflection coefficient
    t12 = 2 * n_bg / (n_bg + n_film)  # transmission coefficient

    r21 = -r12  # reflection coefficient for the reverse direction
    t21 = 2 * n_film / (n_film + n_bg)  # transmission coefficient

    e_j2delta = np.exp(2j * delta)  # phase factor for the round trip in the thin film
    denominator = 1 + r12 * r21 * e_j2delta  # global resonance denominator

    r = (r12 + r21 * e_j2delta) / denominator
    t = (t12 * t21 * np.exp(1j * delta)) / denominator

    # Calculate the reflectivity and transmissivity (intensity coefficients)
    R = np.abs(r) ** 2
    T = np.abs(t) ** 2

    # Check energy conservation
    if not np.isclose(R + T, 1.0, atol=1e-6):
        print(f"Warning: Energy conservation violated. R + T = {R + T}")

    A = t12 / denominator  # amplitude of the forward propagating wave in the thin film
    B = t12 * r21 * e_j2delta / denominator  # amplitude of the backward propagating wave in the thin film

    # Validate that at x = film_start, 1 + r = A + B
    if not np.isclose(1 + r, A + B, atol=1e-6):
        print(f"Warning: Boundary condition at film_start violated. 1 + r = {1 + r}, A + B = {A + B}")

    # Validate that at x = film_end, t = A * exp(i * k_film * d) + B * exp(-i * k_film * d)
    region2_field = A * np.exp(1j * k_film * film_thickness) + B * np.exp(-1j * k_film * film_thickness)
    if not np.isclose(t, region2_field, atol=1e-6):
        print(
            f"Warning: Boundary condition at film_end violated. t = {t}, A * exp(i * k_film * d) + B * exp(-i * k_film * d) = {region2_field}"
        )

    # Define piecewise functions for each region
    def _region_1(x_subset: np.ndarray) -> np.ndarray:
        """Evaluates the incident/reflection zone (x < film_start)."""
        return np.exp(1j * k_bg * (x_subset - film_start)) + r * np.exp(-1j * k_bg * (x_subset - film_start))

    def _region_2(x_subset: np.ndarray) -> np.ndarray:
        """Evaluates the thin film region (film_start <= x <= film_end)."""
        return A * np.exp(1j * k_film * (x_subset - film_start)) + B * np.exp(-1j * k_film * (x_subset - film_start))

    def _region_3(x_subset: np.ndarray) -> np.ndarray:
        """Evaluates the transmission zone (x > film_end)."""
        return t * np.exp(1j * k_bg * (x_subset - film_end))

    condlist = [x < film_start, (x >= film_start) & (x <= film_end), x > film_end]
    funclist = [_region_1, _region_2, _region_3]

    return np.piecewise(x.astype(complex), condlist, funclist), r, t
