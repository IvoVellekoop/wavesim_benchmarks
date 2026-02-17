import sys
import numpy as np
from itertools import product
from timeit import default_timer
from scipy.signal.windows import tukey
from wavesim.utilities.create_medium import sphere_permittivity

sys.path.append(".")
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver
from wavesim_compare.utilities import max_abs_error, relative_error, get_matscat_solution
from wavesim_compare.utilities.plotting import plot_computed_and_reference
from examples import *

# Parameters
sim_size = (24, 24, 24)  # size of simulation domain in x direction in micrometer (μm)
wavelength = 1  # wavelength in micrometer (μm)
pseudo_propagation_distance = 2 * max(sim_size) / wavelength  # pseudo-propagation distance in wavelengths
n_background = 1  # background refractive index
n_sphere = 1.2  # refractive index of sphere
sphere_radius = 6.0  # micrometer (μm)
periodic = [False, False, False]  # for WaveSim
pol = 1  # y-polarization component (x=0, y=1, z=2)

params = dict(
    {
        "sim_size": sim_size,
        "wavelength": wavelength,
        "refractive_index_medium1": n_background,
        "refractive_index_medium2": n_sphere,
        "pseudo_propagation_distance": pseudo_propagation_distance,
        "periodic": periodic,
    }
)

solvers = [WaveSimSolver, MacroMaxSolver, MeepSolver]
run_configs = list(product([params], solvers))

# Loop over params dict-solver combinations over pixel_sizes
pixel_sizes = wavelength / np.array(
    np.concatenate((np.arange(5, 11), np.arange(12, 21, 2)))  # pixel sizes in micrometer (μm)
)
for pixel_size in pixel_sizes:
    ppw = np.round(wavelength / pixel_size).astype(int)
    print(f"points per wavelength: {ppw}")

    # Create custom permittivity
    n_size = (np.array(sim_size) / pixel_size).astype(int)
    permittivity, x_r, y_r, z_r = sphere_permittivity(n_size, pixel_size, sphere_radius, n_sphere**2, n_background**2)
    # To run similar simulation, but without the medium (to get the background field)
    permittivity_bg = np.full(n_size, n_background**2, dtype=np.complex64)

    # Create custom source
    # calculate source prefactor
    k = n_background * 2 * np.pi / wavelength
    prefactor = 2 * k / (1.0j * pixel_size)

    # Linearly-polarized apodized plane wave
    # (filter edges to reduce diffraction and the source extends into the absorbing boundaries)
    src0 = tukey(n_size[0], 0.5).reshape((-1, 1))
    src1 = tukey(n_size[1], 0.5).reshape((1, -1))
    source_values = (prefactor * np.exp(1.0j * k * z_r[0, 0, 0]) * src0 * src1).astype(np.complex64)

    source = Source(
        type="custom",
        position=[pol, 0, 0, 0],  # pol for polarization component
        source_values=source_values,
        source_plane="xy",
    )

    # Run and get solution from the MatScat MATLAB package (https://mathworks.com/matlabcentral/fileexchange/36831-matscat)
    s_ = default_timer()
    u_ref = get_matscat_solution(sphere_radius, n_sphere, n_background, wavelength, x_r, y_r, z_r)[
        pol, ...
    ]  # pol for polarization component
    print(f"MatScat solution in {default_timer() - s_:.2f} s")

    for params, solver in run_configs:
        s = solver(pixel_size=pixel_size, permittivity=permittivity, source=source, **params)

        s_bg = solver(pixel_size=pixel_size, permittivity=permittivity_bg, source=source, **params)

        sim_time_list = []
        for _ in range(5):
            u_sphere, iterations, sim_time_sphere = s.simulate(
                max_iterations=mmax_iterations if s.name == "MacroMax" else None
            )
            u_bg, iterations_bg, sim_time_bg = s_bg.simulate(
                max_iterations=mmax_iterations_bg if s_bg.name == "MacroMax" else None
            )
            sim_time_list.append(round(sim_time_sphere + sim_time_bg, 4))
        sim_time = np.average(sorted(sim_time_list)[:3])

        # Subtract background to get the scattered field
        u = u_sphere - u_bg

        if s.name == "WaveSim":
            mmax_iterations = iterations
            mmax_iterations_bg = iterations_bg

        if s.name == "Meep":
            # Normalize u to minimize ||s.u - u_ref||^2
            # Optimal scaling factor: s = <u, u_ref> / <u, u>
            scale_factor = np.dot(u.conj().flat, u_ref.flat) / np.dot(u.conj().flat, u.flat)
            u = u * scale_factor

        # Compute maximum absolute error and relative error with respect to the analytical solution
        mae = max_abs_error(u, u_ref)
        re = relative_error(u, u_ref)

        stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; MAE {mae:.2e}; RE {re:.2e}"
        print(f"{stats}")

        filename = f"logs/compare_mie_sphere_pxl{pixel_size:.2f}_{s.name}"
        # Plot and save the results
        plot_computed_and_reference(
            u=u[n_size[0] // 2, ...],
            u_ref=u_ref[n_size[0] // 2, ...],
            pixel_size=pixel_size,
            re=re,
            normalize_u=False,
            show=False,
            save=True,
            filename=filename,
        )
        np.save(filename, u)

        if s.name == "Meep":
            device_used = "CPU"
        else:
            device_used = "GPU"

        # Save log
        data = f"Solver {s.name} {device_used}; pixel size {pixel_size:.3f}; " + stats + f"; Times {sim_time_list}\n"
        with open("logs/log_compare_mie_sphere.txt", "a") as file:
            file.write(data)
    print("-" * 100)
