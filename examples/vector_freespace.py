"""
Free-space 3D simulation (vector)
=================================
Compare the performance (accuracy and time, or memory) of Meep, k-Wave, MacroMax, and WaveSim for the (3D) free-space propagation of a plane wave against the analytical solution, for different pixel sizes. The results are saved in log files for further plotting and analysis, and the analytical solution and computed fields are plotted.
"""

# sphinx_gallery_thumbnail_path = "_static/vector_freespace_pxl0.05_WaveSim.png"

import numpy as np

from wavesim_benchmarks import Source
from wavesim_benchmarks.utilities import save_log
from benchmark_utils import (
    accuracy_log_line,
    benchmark_memory_mode,
    benchmark_ppw_range,
    benchmark_repeats,
    build_run_configs,
    describe_memory_limits,
    device_name,
    load_solver_infos,
    run_memory_benchmark,
    run_solver_benchmark,
    scale_to_reference,
)

filename = "logs/vector_freespace"  # for saving logs and results
compare_memory_usage = benchmark_memory_mode()  # set True to compare memory instead of accuracy and time
if compare_memory_usage:
    from wavesim_benchmarks.utilities import get_memory_usage, memory_limit_gb

    print("Comparing memory usage...")
else:
    from wavesim_benchmarks.utilities import (
        analytical_solution_vector,
        max_abs_error,
        relative_error,
        plot_computed_and_reference,
    )

    print("Comparing accuracy and time...")

# Parameters
sim_size = (5, 3, 2)  # size of simulation domain in x direction in micrometer (μm)
wavelength = 1  # wavelength in micrometer (μm)
ppw_range = benchmark_ppw_range(
    np.concatenate((np.arange(3, 11), np.arange(12, 51, 2)))
)  # points per wavelength to loop over
pseudo_propagation_distance = (
    0 if compare_memory_usage else 2 * np.max(sim_size) / wavelength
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

solver_names = ["Meep", "TDMS", "MacroMax", "WaveSim", "WaveSimPro", "WaveSimOld"]
solver_infos = load_solver_infos(solver_names)
run_configs = build_run_configs(solver_infos, params_cpu, gpu_exclusions=("Meep", "TDMS"))

if compare_memory_usage:
    skip_solver = [False] * len(run_configs)
    memory_limits = [memory_limit_gb(bool(params["use_gpu"])) for params, _ in run_configs]
    print(f"Memory limits: {describe_memory_limits(run_configs, memory_limits)}")

# Loop over params dict-solver combinations over ppw_range
for ppw in ppw_range:
    pixel_size = wavelength / ppw  # pixel size in micrometer (μm)
    print(f"points per wavelength: {ppw}, pixel size: {pixel_size:.3f} μm")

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
        device_used = device_name(params, name)

        if compare_memory_usage:
            skip_solver[i] = run_memory_benchmark(
                (solver, name, error),
                [params],
                sim_size=sim_size,
                ppw=ppw,
                pixel_size=pixel_size,
                filename=filename,
                max_memory=memory_limits[i],
                skipped=skip_solver[i],
                memory_runner=get_memory_usage,
                log_writer=save_log,
                repeats=benchmark_repeats(),
            )
        else:
            assert u_ref is not None
            u, s, iterations, sim_time, sim_time_list = run_solver_benchmark(
                solver, params, pixel_size, repeats=benchmark_repeats()
            )
            u = scale_to_reference(u, u_ref)

            # Compute maximum absolute error and relative error with respect to the analytical solution
            mae = max_abs_error(u, u_ref)
            re = relative_error(u, u_ref)

            stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; MAE {mae:.2e}; RE {re:.2e}"
            print(f"{stats} ({device_used})")

            save_log(
                filename,
                accuracy_log_line(
                    s.name, device_used, sim_size, ppw, pixel_size, sim_time, iterations, mae, re, sim_time_list
                ),
            )

            figname = filename + f"_pxl{pixel_size:.3f}_{s.name}"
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
                filename=f"{figname}_real",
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
            np.save(figname, u)
    print("-" * 100)
