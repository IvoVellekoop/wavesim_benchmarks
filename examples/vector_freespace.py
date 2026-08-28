"""
Plane wave in homogeneous medium (vector)
=========================================
Compare the performance (accuracy and time, or memory) of WaveSim, MacroMax, and Meep for simulating propagation of a plane wave in a homogeneous medium for different pixel sizes. The results are saved in log files for further plotting and analysis, and the analytical solution and computed fields are plotted.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from itertools import chain, product
from torch.cuda import max_memory_allocated

from wavesim_compare import Source, MeepSolver, TDMSSolver, MacroMaxSolver, WaveSimSolver
from wavesim_compare.utilities import (
    analytical_solution_vector,
    max_abs_error,
    relative_error,
    plot_computed_and_reference,
    save_log,
    clear_memory,
    get_memory_usage,
    run_single_iteration,
    memory_comparison_settings,
)

filename = "logs/vector_freespace"  # for saving logs and results
compare_memory_usage = False  # set to True to compare memory usage, False to compare accuracy and time
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
if compare_memory_usage:
    print("Comparing memory usage...")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    max_memory, mempool, pinned_mempool, cache = memory_comparison_settings()
    print(f"GPU VRAM (used as memory threshold): {max_memory:.2f} GB")
    skip_solver = [False] * 5  # for 5 solvers (WaveSim and MacroMax on CPU and GPU, Meep on CPU)
    data_mem: list = [None] * 5
else:
    print("Comparing accuracy and time...")

# Parameters
sim_size = (5, 3, 2)  # size of simulation domain in x direction in micrometer (μm)
wavelength = 1  # wavelength in micrometer (μm)
pseudo_propagation_distance = (
    0 if compare_memory_usage else 2 * max(sim_size) / wavelength
)  # pseudo-propagation distance in wavelengths
medium = "homogeneous"
pol = 1  # y-polarization component (x=0, y=1, z=2)
source = Source(
    type="plane_wave",
    position=[
        pol,
        0,
        0,
        0,
    ],  # source polarization component (pol) and top left position in (x, y, z) in micrometer (μm),
    shape=sim_size[1:],  # source shape in micrometer (μm)
    origin="topleft",  # source position is defined with respect to this origin
    source_plane="yz",
)
periodic = [False, True, True]  # whether to use periodic boundary conditions in (x, y, z) directions

params_cpu = dict(
    {
        "sim_size": sim_size,
        "wavelength": wavelength,
        "medium": medium,
        "source": source,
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
    [3]  # , 5, 8, 10, 15, 20]
    # np.concatenate((np.arange(3, 11), np.arange(12, 21, 2)))  # pixel sizes in micrometer (μm)
)
for pixel_size in pixel_sizes:
    ppw = np.round(wavelength / pixel_size).astype(int)
    print(f"points per wavelength: {ppw}")

    if compare_memory_usage:
        u_ref = None  # we don't need the reference solution for memory comparison
    else:
        # Compute the analytical solution
        num_x = int(np.round(sim_size[0] / pixel_size))
        num_y = int(np.round(sim_size[1] / pixel_size))
        num_z = int(np.round(sim_size[2] / pixel_size))
        c_x = np.arange(num_x) * pixel_size
        c_y = np.arange(num_y) * pixel_size
        c_z = np.arange(num_z) * pixel_size
        u_ref = analytical_solution_vector(x=c_x, y=c_y, z=c_z, wavelength=wavelength, polarization=pol)[
            ..., pol
        ]  # pol for polarization component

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
                sim_time_list = []
                peak_memory_list = []
                for _ in range(5):
                    # free (GPU) memory before a simulation run, especially needed for PyTorch after an OOM error
                    clear_memory(mempool, pinned_mempool)
                    if name == "Meep" or not params["use_gpu"]:
                        iterations, sim_time, peak_memory_sphere = get_memory_usage(solver, params)
                    else:
                        iterations, sim_time, peak_memory_sphere = run_single_iteration(solver, params)
                        if name == "MacroMax":  # PyTorch
                            peak_memory = max_memory_allocated() / 1024**3  # in GB
                        elif name == "WaveSim":  # CuPy
                            peak_memory = mempool.total_bytes() / 1024**3  # in GB
                        elif name == "k-Wave":  # Use the memory usage reported by k-Wave
                            pass  # already obtained from .h5 file
                        else:
                            peak_memory = 0.0
                    if peak_memory < 0.01:
                        save_formatting = ".2e"
                        peak_memory_list.append(peak_memory)
                    else:
                        save_formatting = ".2f"
                        peak_memory_list.append(round(peak_memory, 4))
                    sim_time_list.append(round(sim_time, 4))
                    peak_memory_list.append(round(peak_memory, 4))
                    clear_memory(mempool, pinned_mempool)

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
                    f"Solver {name} {device_used}; sim size {sim_size}; pixel size {pixel_size:.3f}; "
                    + stats
                    + f"; max memory {max_memory:.2f} GB; peak memory list {peak_memory_list} \n"
                )
                save_log(f"{filename}_memory_{name}_{device_used}", data_mem[i])
            except error:
                print(f"sim size {sim_size} @ ppw {ppw} too large for {name} ({device_used})")
                skip_solver[i] = True
        else:
            s = solver(pixel_size=pixel_size, **params)

            sim_time_list = []
            for _ in range(1):
                results_dict = s.simulate(
                    alpha=1.0 if name == "WaveSim" else None
                )  # for WaveSim, we set the relaxation parameter for the Richardson iteration to 1.0.
                u = results_dict["u"]
                iterations = results_dict["iterations"]
                sim_time = results_dict["sim_time"]
                sim_time_list.append(round(sim_time, 4))
            sim_time = np.average(sorted(sim_time_list))  # [:3])

            # figname = filename + f"_pxl{pixel_size:.2f}_{s.name}"
            # # Plot and save the results
            # plt.figure(figsize=(12, 7))
            # plt.subplot(221)
            # plt.imshow(u[:, :, 0].real.T, extent=np.array([0, u.shape[0], u.shape[1], 0]) * pixel_size)
            # plt.colorbar(fraction=0.0315, pad=0.04)
            # plt.xlabel("x")
            # plt.ylabel("y")
            # plt.title("XY")

            # plt.subplot(222)
            # plt.imshow(u[0, :, :].real.T, extent=np.array([0, u.shape[1], u.shape[2], 0]) * pixel_size)
            # plt.colorbar(fraction=0.0315, pad=0.04)
            # plt.xlabel("y")
            # plt.ylabel("z")
            # plt.title("YZ")

            # plt.subplot(223)
            # plt.imshow(u[:, 0, :].real.T, extent=np.array([0, u.shape[0], u.shape[2], 0]) * pixel_size)
            # plt.colorbar(fraction=0.0315, pad=0.04)
            # plt.xlabel("x")
            # plt.ylabel("z")
            # plt.title("XZ")

            # plt.tight_layout()
            # figname = filename + f"_pxl{pixel_size:.2f}_{s.name}"
            # plt.savefig(f"{figname}.pdf", bbox_inches="tight", pad_inches=0.03, dpi=300)
            # plt.close("all")

            # assert u.shape == u_ref.shape, f"shape of u {u.shape} != expected output shape {u_ref.shape}"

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
                u=u[:, u.shape[1] // 2, u.shape[2] // 2],
                u_ref=u_ref[:, u_ref.shape[1] // 2, u_ref.shape[2] // 2],
                pixel_size=pixel_size,
                re=re,
                normalize_u=False,
                show=False,
                save=True,
                filename=figname + "_1D_trace",
            )

            plot_computed_and_reference(
                u=u[..., u.shape[2] // 2].real,
                u_ref=u_ref[..., u_ref.shape[2] // 2].real,
                pixel_size=pixel_size,
                re=re,
                normalize_u=False,
                show=False,
                save=True,
                filename=figname,
            )

            plot_computed_and_reference(
                u=u[..., u.shape[2] // 2].imag,
                u_ref=u_ref[..., u_ref.shape[2] // 2].imag,
                pixel_size=pixel_size,
                re=re,
                normalize_u=False,
                show=False,
                save=True,
                filename=f"{figname}_im",
            )
            # np.save(figname, u)
print("-" * 100)
