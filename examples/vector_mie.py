"""
Mie scattering by a sphere (vector)
===================================
Compare the performance (accuracy and time, or memory) of WaveSim, MacroMax, and Meep for simulating Mie scattering by a sphere for different pixel sizes. The results are saved in log files for further plotting and analysis, and the analytical solution and computed fields are plotted.
"""

import os
import numpy as np
from timeit import default_timer
from itertools import chain, product
from torch.cuda import max_memory_allocated
from wavesim.utilities import sphere_permittivity

from wavesim_compare import Source, MeepSolver, TDMSSolver, MacroMaxSolver, WaveSimSolver
from wavesim_compare.utilities import (
    create_mie_source,
    get_matscat_solution,
    max_abs_error,
    relative_error,
    plot_computed_and_reference,
    save_log,
    clear_memory,
    get_memory_usage,
    run_single_iteration,
    memory_comparison_settings,
)

filename = "logs/vector_mie"  # for saving logs and results
compare_memory_usage = False  # set to True to compare memory usage, False to compare accuracy and time
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
if compare_memory_usage:
    print("Comparing memory usage...")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    max_memory, mempool, pinned_mempool, cache = memory_comparison_settings()
    print(f"GPU VRAM (used as memory threshold): {max_memory:.2f} GB")
    skip_solver = [False] * 5
    data_mem: list = [None] * 5
else:
    print("Comparing accuracy and time...")

# Parameters
sim_size = (24, 24, 24)  # size of simulation domain in x direction in micrometer (μm)
wavelength = 1  # wavelength in micrometer (μm)
pseudo_propagation_distance = (
    0 if compare_memory_usage else 2 * max(sim_size) / wavelength
)  # pseudo-propagation distance in wavelengths
n_background = 1  # background refractive index
n_sphere = 1.2  # refractive index of sphere
sphere_radius = 6.0  # micrometer (μm)
periodic = [False, False, False]  # for WaveSim
pol = 1  # y-polarization component (x=0, y=1, z=2)

params_cpu = dict(
    {
        "sim_size": sim_size,
        "wavelength": wavelength,
        "refractive_index_medium1": n_background,
        "refractive_index_medium2": n_sphere,
        "pseudo_propagation_distance": pseudo_propagation_distance,
        "use_gpu": False,
        "periodic": periodic,
    }
)

params_gpu = params_cpu.copy()
params_gpu.update(use_gpu=True)

solvers_names_errors = [
    [MeepSolver, "Meep", MemoryError],
    [TDMSSolver, "TDMS", MemoryError],
    [MacroMaxSolver, "MacroMax", RuntimeError],
    [WaveSimSolver, "WaveSim", MemoryError],
]
solvers_names_errors = [
    f for f in solvers_names_errors if f[0] is not None
]  # filter out solvers that are not installed

runs_cpu = product([params_cpu], solvers_names_errors)
runs_gpu = product(
    [params_gpu], [f for f in solvers_names_errors if f[1] != "Meep" and f[1] != "TDMS"]
)  # Meep does not support GPU, so we only include it in CPU runs
run_configs = list(chain(runs_cpu, runs_gpu))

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

    # Create linearly-polarized apodized plane wave
    source_values = create_mie_source(n_background, wavelength, pixel_size, n_size, z_r)
    source = Source(
        type="custom",
        position=[pol, 0, 0, 0],  # pol for polarization component
        source_values=source_values,
        source_plane="xy",
    )

    if compare_memory_usage:
        u_ref = None  # we don't need the reference solution for memory comparison
    else:
        # Run and get solution from the MatScat MATLAB package (https://mathworks.com/matlabcentral/fileexchange/36831-matscat)
        s_ = default_timer()
        u_ref = get_matscat_solution(sphere_radius, n_sphere, n_background, wavelength, x_r, y_r, z_r)[
            pol, ...
        ]  # pol for polarization component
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
                    # free (GPU) memory before a simulation run, especially needed for PyTorch after an OOM error
                    clear_memory(mempool, pinned_mempool)
                    if name == "Meep" or not params["use_gpu"]:
                        iterations, sim_time_sphere, peak_memory_sphere = get_memory_usage(solver, params)
                        iterations_bg, sim_time_bg, peak_memory_bg = get_memory_usage(solver, params_bg)
                        peak_memory = max(peak_memory_sphere, peak_memory_bg)
                    else:
                        iterations, sim_time_sphere, peak_memory_sphere = run_single_iteration(solver, params)
                        iterations_bg, sim_time_bg, peak_memory_bg = run_single_iteration(solver, params_bg)
                        if name == "MacroMax":  # PyTorch
                            peak_memory = max_memory_allocated() / 1024**3  # in GB
                        elif name == "WaveSim":  # CuPy
                            peak_memory = mempool.total_bytes() / 1024**3  # in GB
                        elif name == "k-Wave":  # Use the memory usage reported by k-Wave
                            peak_memory = max(peak_memory_sphere, peak_memory_bg)
                        else:
                            peak_memory = 0.0
                    sim_time_list.append(round(sim_time_sphere + sim_time_bg, 4))
                    peak_memory_list.append(round(peak_memory, 4))
                    clear_memory(mempool, pinned_mempool)

                peak_memory_avg = np.average(sorted(peak_memory_list)[:3])
                sim_time = np.average(sorted(sim_time_list)[:3])

                stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; peak memory {peak_memory:.2f} GB"
                print(f"{stats} ({device_used})")

                if peak_memory_avg >= max_memory:
                    print(f"No OOM, but peak memory higher than max memory. {peak_memory_avg} > {max_memory}")
                    raise error

                # Save log
                data_mem[i] = (
                    f"Solver {name} {device_used}; sim size {sim_size}; pixel size {pixel_size:.3f}; "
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
            for _ in range(1):
                results_dict_sphere = s.simulate(
                    alpha=1.0 if name == "WaveSim" else None
                )  # for WaveSim, we set the relaxation parameter for the Richardson iteration to 1.0.
                u_sphere = results_dict_sphere["u"]
                iterations = results_dict_sphere["iterations"]
                sim_time_sphere = results_dict_sphere["sim_time"]

                results_dict_bg = s_bg.simulate(
                    alpha=1.0 if name == "WaveSim" else None
                )  # for WaveSim, we set the relaxation parameter for the Richardson iteration to 1.0.
                u_bg = results_dict_bg["u"]
                iterations_bg = results_dict_bg["iterations"]
                sim_time_bg = results_dict_bg["sim_time"]

                sim_time_list.append(round(sim_time_sphere + sim_time_bg, 4))
            sim_time = np.average(sorted(sim_time_list))  # [:3])

            # Subtract background to get the scattered field
            u = u_sphere - u_bg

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
                f"Solver {s.name} {device_used}; pixel size {pixel_size:.3f}; " + stats + f"; Times {sim_time_list}\n"
            )
            save_log(filename, data_time)

            figname = filename + f"_pxl{pixel_size:.2f}_{s.name}"
            # Plot and save the results
            plot_computed_and_reference(
                u=u[n_size[0] // 2, ...],
                u_ref=u_ref[n_size[0] // 2, ...],
                pixel_size=pixel_size,
                re=re,
                normalize_u=False,
                show=False,
                save=True,
                filename=figname,
            )
            np.save(figname, u)
print("-" * 100)
