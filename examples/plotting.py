import numpy as np
import matplotlib.pyplot as plt

filenames = [
    "logs/log_compare_homogeneous_1D.txt",
    "logs/log_compare_plane_wave_homogeneous_2D.txt",
    "logs/log_compare_mie_sphere.txt",
]

params_1d = dict(
    {
        "example": "1d",
        "figsize": (8, 8),
        "nrows": 2,
        "ncols": 2,
        "gridspec_kw": {"hspace": 0.15, "wspace": 0.29},
    }
)

params_2d = params_1d.copy()
params_2d.update(example="2d", figsize=(8, 4), nrows=1, gridspec_kw={"wspace": 0.29})

params_mie = params_1d.copy()
params_mie.update(example="mie")

for params, filename in zip([params_1d, params_2d, params_mie], filenames):
    data = np.loadtxt(filename, dtype=str, delimiter=";")
    wavelength = 1.0

    pixel_size = [data[i, 1] for i in range(len(data))]
    pixel_size = np.array([float(pixel_size[i].split("pixel size ", maxsplit=1)[-1]) for i in range(len(pixel_size))])
    len_ = len(np.unique(pixel_size))
    pixel_size = pixel_size.reshape(len_, -1)
    num_solvers = pixel_size.shape[1]
    ppw = np.round(wavelength / pixel_size).astype(int)

    solver = [data[i, 0] for i in range(len(data))]
    solver = np.array([solver[i].split("Solver ", maxsplit=1)[-1] for i in range(len(solver))])
    solver = solver.reshape(len_, -1)

    sim_time = [data[i, 2] for i in range(len(data))]
    sim_time = [sim_time[i].split("Time ", maxsplit=1)[-1] for i in range(len(sim_time))]
    sim_time = np.array([float(sim_time[i].split(" s", maxsplit=1)[0]) for i in range(len(sim_time))])
    sim_time = sim_time.reshape(len_, -1)

    iterations = [data[i, 3] for i in range(len(data))]
    iterations = np.array([int(iterations[i].split("Iterations ", maxsplit=1)[-1]) for i in range(len(iterations))])
    iterations = iterations.reshape(len_, -1)

    if params["example"] != "2d":
        mae = [data[i, 4] for i in range(len(data))]
        mae = np.array([float(mae[i].split("MAE ", maxsplit=1)[-1]) for i in range(len(mae))])
        mae = mae.reshape(len_, -1)

        re = [data[i, 5] for i in range(len(data))]
        re = np.array([float(re[i].split("RE ", maxsplit=1)[-1]) for i in range(len(re))])
        re = re.reshape(len_, -1)

    fig, axs = plt.subplots(
        figsize=params["figsize"],
        nrows=params["nrows"],
        ncols=params["ncols"],
        sharex=True,
        gridspec_kw=params["gridspec_kw"],
    )

    # list of colours, linetypes, markers
    clm = ["g-o", "b-*", "r-x", "g:o", "b:*"]

    ax0 = axs.flat[0]
    plotter = ax0.plot if params["example"] == "1d" else ax0.semilogy
    for i in range(num_solvers):
        plotter(ppw[:, i], sim_time[:, i], clm[i], lw=1.0, markersize=5, label=solver[0, i])
    if params["example"] == "2d":
        ax0.set_xlabel("Points per wavelength")
        ax0.legend()
    if params["example"] == "mie":
        n = 24 * ppw[:, 2]  # number of voxels in each dimension
        complexity_fdtd = n**4  # complexity is O(N^4) for 3D FFT-based solver like Meep
        complexity_mbs = n**3 * np.log(n)  # complexity is O(N^DlogN) WaveSim and MacroMax

        complexity_fdtd = complexity_fdtd / complexity_fdtd[-1] * sim_time[-1, 2]  # scale to match the last data point
        complexity_mbs = complexity_mbs / complexity_mbs[-1] * sim_time[-1, 0]  # scale to match the last data point
        plotter(ppw[:, 2], complexity_fdtd, "k--", lw=1.0, label=r"$\mathcal{O}(N^4)$")
        plotter(ppw[:, 2], complexity_mbs, "k:", lw=1.0, label=r"$\mathcal{O}(N^3logN)$")
    ax0.legend()
    ax0.set_ylabel("Time (s)")
    ax0.set_xticks([*ppw[:, 0]])
    ax0.grid(True, which="major", linestyle="--", linewidth=0.5)
    ax0.grid(True, which="minor", linestyle=":", linewidth=0.3, axis="y")

    ax1 = axs.flat[1]
    # plotter = ax1.semilogy if params["example"] == "mie" else ax1.plot
    for i in range(num_solvers):
        ax1.semilogy(ppw[:, i], iterations[:, i], clm[i], lw=1.0, markersize=5, label=solver[0, i])
    if params["example"] == "2d":
        ax1.set_xlabel("Points per wavelength")
    ax1.set_ylabel("Iterations")
    ax1.set_xticks([*ppw[:, 0]])
    ax1.set_yticks([1e2, 1e3, 1e4])
    ax1.grid(True, which="major", linestyle="--", linewidth=0.5)
    ax1.grid(True, which="minor", linestyle=":", linewidth=0.3, axis="y")

    if params["example"] != "2d":
        ax2 = axs.flat[2]
        for i in range(num_solvers):
            ax2.semilogy(ppw[:, i], re[:, i], clm[i], lw=1.0, markersize=5, label=solver[0, i])
        ax2.set_xlabel("Points per wavelength")
        ax2.set_ylabel("Relative Error")
        ax2.legend()
        ax2.set_xticks([*ppw[:, 0]])
        ax2.grid(True, which="major", linestyle="--", linewidth=0.5)
        ax2.grid(True, which="minor", linestyle=":", linewidth=0.3, axis="y")

        ax3 = axs.flat[3]
        for i in range(num_solvers):
            ax3.semilogy(ppw[:, i], mae[:, i], clm[i], lw=1.0, markersize=5, label=solver[0, i])
        ax3.set_xlabel("Points per wavelength")
        ax3.set_ylabel("Maximum Absolute Error")
        ax3.set_xticks([*ppw[:, 0]])
        ax3.grid(True, which="major", linestyle="--", linewidth=0.5)
        ax3.grid(True, which="minor", linestyle=":", linewidth=0.3, axis="y")

    # Add text boxes with labels (a), (b), (c), ...
    labels = ["(a)", "(b)", "(c)", "(d)"]
    for i, ax in enumerate(axs.flat):
        ax.text(
            0.5, -0.1 if i < 2 and params["example"] != "2d" else -0.2, labels[i], transform=ax.transAxes, ha="center"
        )

    figname = filename.split(".txt", maxsplit=1)[0]
    plt.savefig(f"{figname}.png", bbox_inches="tight", pad_inches=0.03, dpi=300)
    plt.savefig(f"{figname}.pdf", bbox_inches="tight", pad_inches=0.03, dpi=300)
    plt.close("all")
