"""
Preprocessing of permittivity for subpixel simulations
======================================================
Preprocess the permittivity array using 3 different strategies that we want to compare:
1. High sampling: Sample the permittivity at a high enough resolution to resolve the thin film edges
2. Subpixel averaging (new WaveSimPro feature): Average the permittivities based on the fraction of the pixel that is occupied by each material. This is a simple approach that can be implemented easily.
3. Effective medium approxmation: Use a model such as Bruggeman or Maxwell Garnett to compute the effective permittivity of the thin film region. This is a more sophisticated approach that takes into account the volume fractions of the different materials in the thin film region.
4. Downsampling: Downsample the high resolution permittivity. Filter to avoid aliasing or ringing and then downsample.

5. As a baseline, we will also run a simulation with the original permittivity array without any preprocessing (so, staircase approach?). This will serve as a reference to compare the results of the different preprocessing strategies.
6. And we will compare the results of the different preprocessing strategies with the analytical solution for the Fabry-Perot thin film propagation model.

5 and 6 are not preprocessing strategies, but they are included here for completeness and to provide a reference for the comparison of the different preprocessing strategies.
1, 5 and 6 already implemented. 4 will be implemented at a later stage. 2 and 3 are the main focus of this project and will be implemented in this file.

2 also implemented now.
3 implemented (Bruggeman's model). Maxwell-Garnett is only valid when the volume fraction of the inclusion is small.
"""

import numpy as np


def preprocess_permittivity(
    method: str,
    sim_size: float,
    pixel_size: float,
    wavelength: float,
    n_bg: float,
    n_film: float,
    film_start: float,
    film_end: float,
) -> tuple[np.ndarray, float]:
    """Average the permittivity based on the fraction of the pixel that is occupied by each material. This is a simple approach that can be implemented easily.
    Args:
        method: The method to use for preprocessing. Options are "staircase", "subpixel_average", "high_resolution".
        sim_size: Size of the simulation domain in micrometers.
        pixel_size: Size of each pixel in micrometers.
        n_bg: Refractive index of the background medium.
        n_film: Refractive index of the thin film.
        film_start: Start position of the thin film in micrometers.
        film_end: End position of the thin film in micrometers.
    Returns:
        permittivity: The preprocessed permittivity array. Weighted average of the permittivities based on the fraction of the voxel that is occupied by each material
    """

    num_voxels = int(np.ceil(sim_size / pixel_size))
    # Create a grid of voxel centres
    x = (np.arange(num_voxels) + 0.5) * pixel_size  # voxel centres in micrometers

    x_left = x - pixel_size / 2  # left edge of each voxel

    eps_bg = n_bg**2  # background permittivity
    eps_film = n_film**2  # thin film permittivity

    if method == "bruggeman":
        """Bruggeman's model"""
        # compute the effective permittivity using Bruggeman's model
        # Bruggeman's model: c_bg * (eps_bg - eps_eff) / (eps_bg + 2 * eps_eff) + c_film * (eps_film - eps_eff) / (eps_film + 2 * eps_eff) = 0
        # Rearranging the equation gives a quadratic equation in eps_eff: 2 * eps_eff^2 + (3 * c_bg - 1) * eps_bg * eps_eff + (3 * c_film - 1) * eps_film * eps_eff + eps_bg * eps_film = 0
        # The solution to the quadratic equation is: eps_eff = (-(3 * c_bg - 1) * eps_bg - (3 * c_film - 1) * eps_film + sqrt((3 * c_bg - 1)^2 * eps_bg^2 + 2 * (3 * c_bg - 1) * eps_bg * (3 * c_film - 1) * eps_film + (3 * c_film - 1)^2 * eps_film^2 + 8 * eps_bg * eps_film)) / 4
        # The other solution is not physically meaningful, so we discard it. We also need to ensure that the square root term is non-negative, otherwise we will get complex values for the effective permittivity. If the square root term is negative, we will set it to zero, which corresponds to the case where the effective permittivity is equal to the permittivity of the background medium or the thin film, depending on which material occupies more of the voxel. This is a reasonable approximation, since the effective permittivity should be close to the permittivity of the material that occupies more of the voxel.

        # compute the volume fractions of the background and thin film materials in each voxel
        c_film = (
            np.clip(np.minimum(x_left + pixel_size, film_end) - np.maximum(x_left, film_start), 0, pixel_size)
            / pixel_size
        )
        c_bg = 1 - c_film
        H_b = (3 * c_film - 1) * eps_film + (3 * c_bg - 1) * eps_bg
        sqrt_term = np.sqrt(H_b**2 + 8 * eps_film * eps_bg)
        if sqrt_term.any() < 0:
            sqrt_term *= -1
        return (H_b + sqrt_term) / 4, pixel_size

    if method == "maxwell_garnett":
        # Placeholder for Maxwell-Garnett effective medium theory implementation
        pass

    if method == "high_resolution":
        ppw = int(np.ceil(wavelength / pixel_size))
        # Sample the permittivity at a high enough resolution to resolve the thin film edges as integer number of voxels
        tol = 1e-9  # tolerance for film edges to be considered resolved as integer number of voxels
        while not (
            np.any(np.abs(x_left - film_start) < tol) and np.any(np.abs(x_left - film_end) < tol)
        ):  # increase the ppw until the thin film edges are resolved as integer number of voxels
            ppw += 1
            pixel_size = wavelength / ppw
            num_voxels = int(np.ceil(sim_size / pixel_size))
            x_left = np.arange(num_voxels) * pixel_size  # left edge of each voxel
        # ppw *= 10  # over sample the permittivity
        # ppw = 200
        pixel_size = wavelength / ppw
        num_voxels = int(np.ceil(sim_size / pixel_size))
        x = (np.arange(num_voxels) + 0.5) * pixel_size  # voxel centres in micrometers
        x_left = x - pixel_size / 2  # left edge of each voxel
        method = "staircase"  # use the staircase method for the high resolution permittivity

    # Overlap function to compute the fraction of each voxel that is occupied by the thin film
    f = np.clip(np.minimum(x_left + pixel_size, film_end) - np.maximum(x_left, film_start), 0, pixel_size) / pixel_size

    if method == "staircase":
        tolerance = 1e-9 * pixel_size  # tolerance for the centre to be considered on the face
        f = ((x >= film_start - tolerance) & (x <= film_end + tolerance)).astype(
            float
        )  # 1 if the voxel centre is within the thin film, 0 otherwise
    return (eps_bg * (1 - f) + eps_film * f), pixel_size


# test the subpixel_average function
if __name__ == "__main__":
    sim_size = 5.0
    pixel_size = 0.5
    wavelength = 1.0
    n_bg = 1.0
    n_film = 2.0
    film_start = 2.25
    film_end = 3.75

    x = np.arange(0, sim_size, pixel_size)
    print(f"grid:\t\t {x + 0.25}")

    # Generate permittivity profile for the thin film
    permittivity = np.ones_like(x, dtype=float) * n_bg**2  # background permittivity
    permittivity[(x >= film_start) & (x <= film_end)] = n_film**2  # thin film permittivity

    # call the preprocess_permittivity function
    permittivity_staircase, _ = preprocess_permittivity(
        "staircase", sim_size, pixel_size, wavelength, n_bg, n_film, film_start, film_end
    )
    permittivity_subpixel, _ = preprocess_permittivity(
        "subpixel_average", sim_size, pixel_size, wavelength, n_bg, n_film, film_start, film_end
    )

    permittivity_bruggeman, _ = preprocess_permittivity(
        "bruggeman", sim_size, pixel_size, wavelength, n_bg, n_film, film_start, film_end
    )

    # print the original and subpixel averaged permittivity arrays
    print("Original:\t", permittivity)
    print("Staircase:\t", permittivity_staircase)
    print("Subpixel:\t", permittivity_subpixel)
    print("Bruggeman:\t", permittivity_bruggeman)
