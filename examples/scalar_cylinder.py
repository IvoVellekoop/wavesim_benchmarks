"""
Scattering of a plane wave by a cylinder (scalar, 2D)
=====================================================
Compare the performance (accuracy and time, or memory) of Meep, k-Wave, MacroMax, and WaveSim for the (2D) scattering of a plane wave by a cylinder for different pixel sizes. The results are saved in log files for further plotting and analysis, and the analytical solution and computed fields are plotted.
"""

import numpy as np
from itertools import chain, product

from wavesim_compare import Source, MeepSolver, kWaveSolver, MacroMaxSolver, WaveSimSolver
from wavesim_compare.utilities import create_cylinder, create_mie_source, save_log

filename = "logs/scalar_cylinder"  # for saving logs and results
compare_memory_usage = False  # set to True to compare memory usage, False to compare accuracy and time
if compare_memory_usage:
    from wavesim_compare.utilities import get_memory_usage, max_memory

    print("Comparing memory usage...")
    print(f"GPU VRAM (used as memory threshold): {max_memory:.2f} GB")
else:
    from timeit import default_timer
    from wavesim_compare.utilities import (
        get_matscat_solution,
        max_abs_error,
        relative_error,
        plot_computed_and_reference,
    )

    print("Comparing accuracy and time...")

# Parameters
sim_size = (24.0, 24.0)  # size of simulation domain in micrometer (μm)
wavelength = 1.0  # wavelength in micrometer (μm)
ppw_range = np.concatenate((np.arange(3, 11), np.arange(12, 21, 2)))  # points per wavelength to loop over
pseudo_propagation_distance = (
    0 if compare_memory_usage else 2 * max(sim_size) / wavelength
)  # pseudo-propagation distance in wavelengths
n_background = 1.0  # background refractive index
n_cylinder = 1.2  # refractive index of cylinder
cylinder_radius = 6.0  # micrometer (μm)
periodic = [
    False,
    False,
    True,
]  # whether to use periodic boundary conditions in (x, y, z) directions

params_cpu = dict(
    {
        "sim_size": sim_size,
        "wavelength": wavelength,
        "refractive_index_medium1": n_background,
        "refractive_index_medium2": n_cylinder,
        "pseudo_propagation_distance": pseudo_propagation_distance,
        "use_gpu": False,
        "periodic": periodic,
    }
)

params_gpu = params_cpu.copy()
params_gpu.update(use_gpu=True)

solvers_names_errors = [
    [MeepSolver, "Meep", MemoryError],
    [kWaveSolver, "kWave", MemoryError],
    [MacroMaxSolver, "MacroMax", RuntimeError],
    [WaveSimSolver, "WaveSim", MemoryError],
]
solvers_names_errors = [
    f for f in solvers_names_errors if f[0] is not None
]  # filter out solvers that are not installed

runs_cpu = product([params_cpu], solvers_names_errors)
runs_gpu = product(
    [params_gpu], [f for f in solvers_names_errors if f[1] != "Meep"]
)  # Meep does not support GPU, so we only include it in CPU runs
run_configs = list(chain(runs_cpu, runs_gpu))

if compare_memory_usage:
    # create empty lists for all solvers. Usually 7 (Meep on CPU. k-Wave, MacroMax, and WaveSim on CPU and GPU)
    skip_solver = [False] * len(run_configs)
    data_mem: list = [None] * len(run_configs)

# Loop over params dict-solver combinations over ppw_range
for ppw in ppw_range:
    pixel_size = wavelength / ppw  # pixel size in micrometer (μm)
    print(f"points per wavelength: {ppw}, pixel size: {pixel_size:.3f} μm")

    # Create custom permittivity
    n_size = (np.array(sim_size) / pixel_size).astype(int)
    permittivity, x_r, y_r, z_r = create_cylinder(
        (*n_size, n_size[0]), pixel_size, cylinder_radius, n_cylinder**2, n_background**2
    )
    permittivity = permittivity[..., 0]  # for scalar simulation, we take only the circle
    # To run similar simulation, but without the medium (to get the background field)
    permittivity_bg = np.full(n_size, n_background**2, dtype=np.complex64)

    # Create linearly-polarized apodized plane wave
    source_values = create_mie_source(n_background, wavelength, pixel_size, n_size[0], y_r[..., 0]).real.astype(
        np.float32
    )
    source = Source(
        type="custom",
        position=[0, 0, 0],
        source_values=source_values,
        source_plane="x",
    )

    if compare_memory_usage:
        u_ref = None  # we don't need the reference solution for memory comparison
    else:
        # Run and get solution from the MatScat MATLAB package (https://mathworks.com/matlabcentral/fileexchange/36831-matscat)
        s_ = default_timer()
        u_ref = get_matscat_solution(
            cylinder_radius, n_cylinder, n_background, wavelength, x_r, y_r, z_r, sphere=False
        )[
            2, ..., 0
        ]  # z polarization component (2) for TE mode, and we take the circle (0) for scalar simulation
        print(f"MatScat solution in {default_timer() - s_:.2f} s")

    for i, (params, (solver, name, error)) in enumerate(run_configs):
        if not params["use_gpu"] or name == "Meep":
            device_used = "CPU"
        else:
            device_used = "GPU"

        if compare_memory_usage:
            if skip_solver[i]:
                print(f"not running {name} {device_used} [{i}]")
                continue

            try:
                params["pixel_size"] = pixel_size
                params["source"] = source

                params_bg = params.copy()
                params_bg["permittivity"] = permittivity_bg

                params["permittivity"] = permittivity

                sim_time_list = []
                peak_memory_list = []
                for _ in range(5):
                    iterations, sim_time_cylinder, peak_memory_cylinder = get_memory_usage(solver, params)
                    iterations_bg, sim_time_bg, peak_memory_bg = get_memory_usage(solver, params_bg)
                    peak_memory = max(peak_memory_cylinder, peak_memory_bg)
                    if peak_memory < 0.01:
                        save_formatting = ".2e"
                        peak_memory_list.append(peak_memory)
                    else:
                        save_formatting = ".2f"
                        peak_memory_list.append(round(peak_memory, 4))
                    sim_time_list.append(round(sim_time_cylinder + sim_time_bg, 4))

                peak_memory_avg = np.average(sorted(peak_memory_list)[:3])
                sim_time = np.average(sorted(sim_time_list)[:3])

                stats = (
                    f"Time {sim_time:2.2f} s; Iterations {iterations}; peak memory {peak_memory:{save_formatting}} GB"
                )
                print(f"{stats} ({device_used})")

                if peak_memory_avg >= max_memory:
                    print(f"No OOM, but peak memory higher than max memory. {peak_memory_avg} > {max_memory}")
                    raise error

                # Save log
                data_mem[i] = (
                    f"Solver {name} {device_used}; sim size {sim_size}; ppw {ppw}; pixel size {pixel_size:.3f}; "
                    + stats
                    + f"; max memory {max_memory:.2f} GB; peak memory list {peak_memory_list} \n"
                )
                save_log(f"{filename}_memory_{name}_{device_used}", data_mem[i])
            except error:
                print(f"sim size {sim_size} @ ppw {ppw} too large for {name} ({device_used})")
                skip_solver[i] = True
        else:
            s = solver(pixel_size=pixel_size, permittivity=permittivity, source=source, **params)

            s_bg = solver(
                pixel_size=pixel_size, permittivity=permittivity_bg, source=source, **params, filename="background"
            )

            sim_time_list = []
            for _ in range(5):
                results_dict_cylinder = s.simulate(
                    alpha=1.0 if name == "WaveSim" else None
                )  # for WaveSim, we set the relaxation parameter for the Richardson iteration to 1.0.
                u_cylinder = results_dict_cylinder["u"]
                iterations = results_dict_cylinder["iterations"]
                sim_time_cylinder = results_dict_cylinder["sim_time"]

                results_dict_bg = s_bg.simulate(
                    alpha=1.0 if name == "WaveSim" else None
                )  # for WaveSim, we set the relaxation parameter for the Richardson iteration to 1.0.
                u_bg = results_dict_bg["u"]
                iterations_bg = results_dict_bg["iterations"]
                sim_time_bg = results_dict_bg["sim_time"]

                sim_time_list.append(round(sim_time_cylinder + sim_time_bg, 4))
            sim_time = np.average(sorted(sim_time_list)[:3])

            # Subtract background to get the scattered field
            u = u_cylinder - u_bg

            # Normalize u to minimize ||s.u - u_ref||^2
            # Optimal scaling factor: s = <u, u_ref> / <u, u>
            scale_factor = np.dot(u.conj().flat, u_ref.flat) / np.dot(u.conj().flat, u.flat)
            u = u * scale_factor

            # Compute maximum absolute error and relative error with respect to the analytical solution
            mae = max_abs_error(u, u_ref)
            re = relative_error(u, u_ref)

            stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; MAE {mae:.2e}; RE {re:.2e}"
            print(f"{stats} ({device_used})")

            # Save log
            data_time = (
                f"Solver {s.name} {device_used}; sim size {sim_size}; ppw {ppw}; pixel size {pixel_size:.3f}; "
                + stats
                + f"; Times {sim_time_list}\n"
            )
            save_log(filename, data_time)

            figname = filename + f"_pxl{pixel_size:.2f}_{s.name}"
            # Plot and save the results
            plot_computed_and_reference(
                u=u,
                u_ref=u_ref,
                pixel_size=pixel_size,
                re=re,
                normalize_u=False,
                show=False,
                save=True,
                filename=figname,
            )
            np.save(figname, u)
    print("-" * 100)
