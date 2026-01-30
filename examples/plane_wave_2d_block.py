"""
Plane wave in 2D medium with a block
====================================
A common script to simulate propagation of a plane wave in a
2D medium with a block of a different material using WaveSim,
MacroMax and Meep. This script is used to make sure that the
custom source and medium definitions in Meep are correct.
"""

import sys
import numpy as np
from itertools import product

sys.path.append(".")
from wavesim_compare.source import Source
from wavesim_compare.solver import WaveSimSolver, MacroMaxSolver, MeepSolver
from wavesim_compare.utilities.plotting import plot_computed
from examples import *

# Parameters
sim_size = (5, 10)  # size of simulation domain in x direction in micrometer (μm)
wavelength = 1  # wavelength in micrometer (μm)
pixel_size = wavelength / 10  # pixel size in micrometer (μm)
print(f"points per wavelength: {wavelength / pixel_size:.0f}")
pseudo_propagation_distance = 2 * max(sim_size) / wavelength  # pseudo-propagation distance in wavelengths
medium = "homogeneous"
source = Source(
    type="plane_wave",
    position=[1, 0, 0, 0],  # source top left position in (x, y, z) in micrometer (μm)
    shape=sim_size[1],  # source shape in micrometer (μm)
    origin="topleft",  # source position is defined with respect to this origin
    source_plane="y",
)
periodic = [False, False, True]  # for WaveSim

n_size = (np.array(sim_size) / pixel_size).astype(int)
n_background = 1  # background refractive index
n_material = 1.2 + 0.1j  # refractive index of material
permittivity = np.full(n_size, n_background**2, dtype=np.complex64)
permittivity[10:20, 20:50] = n_material**2

params = dict(
    {
        "sim_size": sim_size,
        "wavelength": wavelength,
        "pixel_size": pixel_size,
        "source": source,
        "refractive_index_medium1": n_background,
        "refractive_index_medium2": n_material,
        "permittivity": permittivity,
        "pseudo_propagation_distance": pseudo_propagation_distance,
        "periodic": periodic,
    }
)

solvers = [WaveSimSolver, MacroMaxSolver, MeepSolver]
run_configs = list(product([params], solvers))

for params, solver in run_configs:
    s = solver(**params)

    sim_time_list = []
    for _ in range(5):
        u, iterations, sim_time = s.simulate(max_iterations=mmax_iterations if s.name == "MacroMax" else None)
        sim_time_list.append(round(sim_time, 4))
    sim_time = np.average(sorted(sim_time_list)[:3])

    if s.name == "WaveSim":
        mmax_iterations = iterations

    # Plot the results
    plot_computed(
        u=u,
        pixel_size=pixel_size,
        normalize_u=False,
        show=False,
        save=True,
        filename=f"logs/plane_wave_2D_pxl{pixel_size:.2f}_{s.name}",
    )

    stats = f"Time {sim_time:2.2f} s; Iterations {iterations}"
    print(f"{stats}")

    if s.name == "Meep":
        device_used = "CPU"
    else:
        device_used = "GPU"

    # Save log
    data = f"Solver {s.name} {device_used}; pixel size {pixel_size:.3f}; " + stats + f"; Times {sim_time_list} \n"
    with open("logs/log_plane_wave_2D.txt", "a") as file:
        file.write(data)
print("-" * 100)
