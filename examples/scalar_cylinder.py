"""
Scattering of a plane wave by a cylinder (scalar, 2D)
=====================================================
Compare the performance (accuracy and time, or memory) of Meep, k-Wave, MacroMax, and WaveSim for the (2D) scattering of a plane wave by a cylinder for different pixel sizes. The results are saved in log files for further plotting and analysis, and the analytical solution and computed fields are plotted.
"""

# sphinx_gallery_thumbnail_path = "_static/scalar_cylinder_pxl0.333_WaveSim.png"

import numpy as np

from wavesim_benchmarks import Source
from wavesim_benchmarks.utilities import create_cylinder, create_mie_source, save_log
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

filename = "logs/scalar_cylinder"  # for saving logs and results
compare_memory_usage = benchmark_memory_mode()  # set True to compare memory instead of accuracy and time
if compare_memory_usage:
    from wavesim_benchmarks.utilities import get_memory_usage, memory_limit_gb

    print("Comparing memory usage...")
else:
    from timeit import default_timer
    from wavesim_benchmarks.utilities import (
        get_matscat_solution,
        max_abs_error,
        relative_error,
        plot_computed_and_reference,
    )

    print("Comparing accuracy and time...")

# Parameters
sim_size = (24.0, 24.0)  # size of simulation domain in micrometer (μm)
wavelength = 1.0  # wavelength in micrometer (μm)
ppw_range = benchmark_ppw_range(
    np.concatenate((np.arange(3, 11), np.arange(12, 21, 2)))
)  # points per wavelength to loop over
pseudo_propagation_distance = (
    0 if compare_memory_usage else 2 * np.max(sim_size) / wavelength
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

solver_names = ["Meep", "kWave", "kWavePython", "MacroMax", "WaveSim", "WaveSimPro", "WaveSimOld"]
solver_infos = load_solver_infos(solver_names)
run_configs = build_run_configs(solver_infos, params_cpu, gpu_exclusions=("Meep",))

if compare_memory_usage:
    skip_solver = [False] * len(run_configs)
    memory_limits = [memory_limit_gb(bool(params["use_gpu"])) for params, _ in run_configs]
    print(f"Memory limits: {describe_memory_limits(run_configs, memory_limits)}")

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
            cylinder_radius, n_cylinder, n_background, wavelength, x_r, y_r, z_r[..., :1], sphere=False
        )[
            2, ...
        ]  # z polarization component (2) for TE mode
        print(f"MatScat solution in {default_timer() - s_:.2f} s")

    for i, (params, (solver, name, error)) in enumerate(run_configs):
        device_used = device_name(params, name)

        if compare_memory_usage:
            params_cylinder = {**params, "source": source, "permittivity": permittivity}
            params_bg = {**params, "source": source, "permittivity": permittivity_bg}
            skip_solver[i] = run_memory_benchmark(
                (solver, name, error),
                [params_cylinder, params_bg],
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
                solver,
                {**params, "permittivity": permittivity, "source": source},
                pixel_size,
                repeats=benchmark_repeats(),
                background_params={**params, "permittivity": permittivity_bg, "source": source},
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
