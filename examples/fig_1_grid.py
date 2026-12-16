"""
Figure 1: Plot fields in a grid layout
======================================
Generate Fig. 1 in the paper, which shows the analytical solution and the relative error of the numerical solution from all the solvers in a grid layout.

The first row shows the analytical solution and the relative error of the numerical solutions from each solver with the analytical solution for a coarse pixel size (~ wavelength / 3 or 5).
The second row shows the same, but for a fine pixel size (~ wavelength / 20).
"""

# sphinx_gallery_thumbnail_path = "_static/fig_1_scalar_cylinder_grid.png"

import numpy as np
from timeit import default_timer

import matplotlib.pyplot as plt
from matplotlib import rc, rcParams, colors, colorizer

from wavesim_benchmarks.utilities import create_cylinder, get_matscat_solution, relative_error, parula_map

font = {"family": "serif", "serif": ["Times New Roman"], "size": 13}
rc("font", **font)
rcParams["mathtext.fontset"] = "cm"

# Compute the analytical solution and load the saved numerical solutions
filename = "scalar_cylinder"  # for saving logs and results
kwavepython = True  # set to True if you want to use results from k-Wave Python, False if you want to use results from k-Wave MATLAB

# Parameters
sim_size = (24.0, 24.0)  # size of simulation domain in x direction in micrometer (μm)
wavelength = 1.0  # wavelength in micrometer (μm)
n_background = 1.0  # background refractive index
n_cylinder = 1.2  # refractive index of cylinder
cylinder_radius = 6.0  # micrometer (μm)

ppws = np.array([3, 20])  # point per wavelength (ppw) values for coarse and fine simulations

u_ref_list = []
wavesimpro_list = []
wavesim_list = []
macromax_list = []
kwave_list = []
meep_list = []
for ppw in ppws:
    pixel_size = wavelength / ppw
    print(f"ppw {ppw}")

    # Create custom permittivity
    n_size = (np.array(sim_size) / pixel_size).astype(int)
    _, x_r, y_r, z_r = create_cylinder(
        (*n_size, n_size[0]), pixel_size, cylinder_radius, n_cylinder**2, n_background**2
    )

    # Analytical solution: Load or run and get
    try:
        u_ref = np.load(f"logs/{filename}_pxl{pixel_size:.2f}_analytical.npy", mmap_mode="r")
        print("Loaded analytical solution from logs")
    except:
        print("Analytical solution not found in logs, running MatScat to get the solution. Might take a while...")
        # Run and get solution from the MatScat MATLAB package (https://mathworks.com/matlabcentral/fileexchange/36831-matscat)
        s_ = default_timer()
        u_ref = get_matscat_solution(
            cylinder_radius, n_cylinder, n_background, wavelength, x_r, y_r, z_r[..., :1], sphere=False
        )[
            2, ...
        ]  # z polarization component (2) for TE mode, and we take the circle (0) for scalar simulation
        print(f"MatScat solution in {default_timer() - s_:.2f} s")
        np.save(f"logs/{filename}_pxl{pixel_size:.2f}_analytical", u_ref)
    u_ref_list.append(u_ref)

    wavesimpro_list.append(np.load(f"logs/{filename}_pxl{pixel_size:.3f}_WaveSimPro.npy", mmap_mode="r"))
    wavesim_list.append(np.load(f"logs/{filename}_pxl{pixel_size:.3f}_WaveSim.npy", mmap_mode="r"))
    macromax_list.append(np.load(f"logs/{filename}_pxl{pixel_size:.3f}_MacroMax.npy", mmap_mode="r"))
    if kwavepython:
        kwave_list.append(np.load(f"logs/{filename}_pxl{pixel_size:.3f}_kWavePython.npy", mmap_mode="r"))
    else:
        kwave_list.append(np.load(f"logs/{filename}_pxl{pixel_size:.3f}_kWave.npy", mmap_mode="r"))
    meep_list.append(np.load(f"logs/{filename}_pxl{pixel_size:.3f}_Meep.npy", mmap_mode="r"))

# Plot

fig = plt.figure(figsize=(12, 6), constrained_layout=True)
subfigs = fig.subfigures(nrows=2, ncols=1, height_ratios=[0.85, 1], hspace=-5)

extent = [-sim_size[0] / 2, sim_size[0] / 2, -sim_size[1] / 2, sim_size[1] / 2]

diff_list = []
for row, _ in enumerate(subfigs):
    diff_list.append(
        [
            np.abs(meep_list[row] - u_ref_list[row]).min(),
            np.abs(meep_list[row] - u_ref_list[row]).max(),
            np.abs(kwave_list[row] - u_ref_list[row]).min(),
            np.abs(kwave_list[row] - u_ref_list[row]).max(),
            np.abs(macromax_list[row] - u_ref_list[row]).min(),
            np.abs(macromax_list[row] - u_ref_list[row]).max(),
            np.abs(wavesim_list[row] - u_ref_list[row]).min(),
            np.abs(wavesim_list[row] - u_ref_list[row]).max(),
            np.abs(wavesimpro_list[row] - u_ref_list[row]).min(),
            np.abs(wavesimpro_list[row] - u_ref_list[row]).max(),
        ]
    )
# norm = colors.Normalize(vmin=np.min(diff_list), vmax=np.max(diff_list))
# colorizer_ = colorizer.Colorizer(norm=norm, cmap="hot")

# Use a LogNorm for the colorbar to better visualize the differences
norm = colors.LogNorm(vmin=np.min(diff_list), vmax=np.max(diff_list))
colorizer_ = colorizer.Colorizer(norm=norm, cmap="inferno")

data_list = [None] * 5
diff_list = [None] * 5
for row, subfig in enumerate(subfigs):
    subfig.suptitle(f"Points per wavelength: {ppws[row]}", style="italic", y=0.96 if row == 1 else None)

    axs = subfig.subplots(
        nrows=1,
        ncols=6,
        sharex=True,
        sharey=True,
    )
    data_list = [meep_list[row], kwave_list[row], macromax_list[row], wavesim_list[row], wavesimpro_list[row]]
    diff_list = [
        np.abs(meep_list[row] - u_ref_list[row]),
        np.abs(kwave_list[row] - u_ref_list[row]),
        np.abs(macromax_list[row] - u_ref_list[row]),
        np.abs(wavesim_list[row] - u_ref_list[row]),
        np.abs(wavesimpro_list[row] - u_ref_list[row]),
    ]

    im0 = axs[0].imshow(
        np.abs(u_ref_list[row]),
        cmap=parula_map,
        extent=extent,
    )
    axs[0].set_title("Analytical\nsolution")
    axs[0].set_ylabel(r"$\lambda$")
    plt.colorbar(im0, ax=axs[0], fraction=0.05, pad=0.04, label=r"|$\boldsymbol{x}_{\mathrm{ref}}$|")

    names = ["Meep", "k-Wave", "MacroMax", "WaveSim", "WaveSimPro"]
    images = []
    for ax, diff, data, name in zip(axs[1:], diff_list, data_list, names):
        images.append(ax.imshow(diff, colorizer=colorizer_, extent=extent))
        ax.set_title(name, pad=20)
        ax.text(0, 13, f"RE={relative_error(data, u_ref_list[row]):.2e}", ha="center", fontsize=11)
        if row == 1:
            ax.set_xlabel(r"$\lambda$")

    for ax in axs:
        ax.set_xticklabels([]) if row == 0 else None
        ax.set_xlabel(r"$\lambda$") if row == 1 else None

    plt.colorbar(
        images[0], ax=axs[1:], fraction=0.0094, pad=0.01, label=r"|$\boldsymbol{x} - \boldsymbol{x}_{\mathrm{ref}}$|"
    )

figname = f"logs/fig_1_{filename}_grid"
plt.savefig(f"{figname}.png", bbox_inches="tight", pad_inches=0.03, dpi=300)
plt.savefig(f"{figname}.pdf", bbox_inches="tight", pad_inches=0.03, dpi=300)
plt.close("all")
