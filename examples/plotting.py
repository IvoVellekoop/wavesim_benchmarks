import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc, rcParams
from matplotlib.patches import FancyArrowPatch, Rectangle

# font = {"family": "serif", "serif": ["Times New Roman"], "size": 13}
font = {"family": "sans-serif", "serif": ["Arial"], "size": 7}
rc("font", **font)
rcParams["mathtext.fontset"] = "cm"

filenames = [
    "logs/mie_vector",
]

params_mie_vector = dict(
    {
        "example": "mie_vector",
        "figsize": (8, 4),
        "nrows": 1,
        "ncols": 2,
        # "gridspec_kw": {"hspace": 0.15, "wspace": 0.29},
        "gridspec_kw": {"hspace": 0.15, "wspace": 0.75},
    }
)

for params, filename in zip([params_mie_vector], filenames):
    data = np.loadtxt(f"{filename}.txt", dtype=str, delimiter=";")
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
    iterations = np.array([float(iterations[i].split("Iterations ", maxsplit=1)[-1]) for i in range(len(iterations))])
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
        sharex=False,
        gridspec_kw=params["gridspec_kw"],
    )

    # list of colours, linetypes, markers, marker facecolors for each solver
    c_meep = "#CCBB44"
    c_wavesim = "#228833"
    c_macromax = "#4477AA"
    c = [c_wavesim, c_macromax, c_meep, c_wavesim, c_macromax]
    linestyle = [":", ":", ":", "-", "-"]
    marker = ["o", "X", "*", "o", "X"]
    c_unfilled = "w"  # "none"
    facecolors = [c_unfilled, c_unfilled, c_unfilled, c_wavesim, c_macromax]  # keep CPU runs unfilled
    red = "#EE6677"

    # First subplot: relative error vs time
    ax0 = axs.flat[0]
    for i in range(num_solvers):
        # plot the line connecting the points for better visibility
        ax0.loglog(
            re[:, i],
            sim_time[:, i],
            c=c[i],
            lw=0.75,
            zorder=0,
        )
        # plot the scatter points with marker size proportional to points per wavelength ^ 1.5
        scatter = ax0.scatter(
            re[:, i],
            sim_time[:, i],
            s=(ppw[:, i]) ** 1.5,
            color=c[i],
            marker=marker[i],
            lw=0.75,
            edgecolors=c[i],
            facecolors=facecolors[i],
            label=solver[0, i],
            zorder=1,
        )

    # set axis limits with some margins
    xmin, xmax = 0.8 * np.nanmin(re), 1.2 * np.nanmax(re)
    ymin, ymax = 0.8 * np.nanmin(sim_time), 1.5 * np.nanmax(sim_time)

    # highlight the region with insufficient accuracy (relative error > 0.1) and add text annotation
    ax0.add_patch(
        Rectangle(
            (1e-1, ymin),
            xmax,
            ymax,
            hatch="//",
            alpha=0.5,
            edgecolor=red,
            facecolor="none",
            linestyle=":",
            zorder=-1,
        )
    )
    ax0.text(
        0.75,
        0.5,
        "Insufficient accuracy",
        color=red,
        horizontalalignment="center",
        verticalalignment="center",
        transform=ax0.transAxes,
        bbox=dict(facecolor="white", alpha=0.5, edgecolor="none"),
    )

    # add arrows pointing to lower relative error and time to show the desired direction
    ax0.add_patch(FancyArrowPatch((0.4, 0.2), (0.2, 0.2), mutation_scale=10, transform=ax0.transAxes, color="black"))
    ax0.text(
        0.3,
        0.17,
        "Lower error",
        horizontalalignment="center",
        verticalalignment="center",
        transform=ax0.transAxes,
    )
    ax0.add_patch(FancyArrowPatch((0.2, 0.4), (0.2, 0.2), mutation_scale=10, transform=ax0.transAxes, color="black"))
    ax0.text(
        0.17,
        0.3,
        "Lower time",
        horizontalalignment="center",
        verticalalignment="center",
        rotation=90,
        transform=ax0.transAxes,
    )

    # legend1 = ax0.legend(loc="upper left", bbox_to_anchor=(0.14, 1))
    # ax0.add_artist(legend1)
    # # produce a legend with a cross-section of sizes from the scatter
    # handles, _ = scatter.legend_elements(prop="sizes", alpha=0.6)
    # labels = ppw[:, 0]
    # legend2 = ax0.legend(
    #     handles,
    #     labels,
    #     title="Points per wavelength",
    #     loc="lower right",
    # )

    ax0.set_xlim(xmin, xmax)
    ax0.set_ylim(ymin, ymax)
    ax0.set_ylabel("Time (s)")
    ax0.set_xlabel("Relative error")
    ax0.grid(True, which="major", linestyle="--", linewidth=0.5)
    ax0.grid(True, which="minor", linestyle=":", linewidth=0.3, axis="y")

    # Second subplot: relative error vs memory usage
    mem_filenames = [
        f"{filename}_memory_Meep_CPU",
        f"{filename}_memory_MacroMax_CPU",
        f"{filename}_memory_MacroMax_GPU",
        f"{filename}_memory_WaveSim_CPU",
        f"{filename}_memory_WaveSim_GPU",
    ]

    num_solvers = len(mem_filenames)
    pixel_size_list: list = [None] * num_solvers
    solver_list: list = [None] * num_solvers
    memory_usage_list: list = [None] * num_solvers

    for idx, mem_filename in enumerate(mem_filenames):
        data = np.loadtxt(f"{mem_filename}.txt", dtype=str, delimiter=";")

        pixel_size = [data[i, 2] for i in range(len(data))]
        pixel_size = np.array(
            [float(pixel_size[i].split("pixel size ", maxsplit=1)[-1]) for i in range(len(pixel_size))]
        )
        pixel_size_list[idx] = pixel_size

        solver = [data[i, 0] for i in range(len(data))]
        solver = np.array([solver[i].split("Solver ", maxsplit=1)[-1] for i in range(len(solver))])
        solver_list[idx] = solver

        memory_usage = [data[i, 5] for i in range(len(data))]
        memory_usage = [memory_usage[i].split("peak memory ", maxsplit=1)[-1] for i in range(len(memory_usage))]
        memory_usage = np.array([float(memory_usage[i].split(" GB", maxsplit=1)[0]) for i in range(len(memory_usage))])
        memory_usage_list[idx] = memory_usage

        if idx == 0:
            max_memory = data[0, 6]
            max_memory = max_memory.split("max memory ", maxsplit=1)[-1]
            max_memory = float(max_memory.split(" GB", maxsplit=1)[0])

    ax1 = axs.flat[1]
    for i in range(num_solvers):
        # plot the line connecting the points for better visibility
        ax1.semilogx(
            re[:, i],
            memory_usage_list[i][:7],
            c=c[i],
            lw=0.75,
            zorder=0,
        )
        # plot the scatter points with marker size proportional to points per wavelength ^1.5
        scatter = ax1.scatter(
            re[:, i],
            memory_usage_list[i][:7],
            s=(ppw[:, i]) ** 1.5,
            color=c[i],
            marker=marker[i],
            lw=0.75,
            edgecolors=c[i],
            facecolors=facecolors[i],
            # label=solver_list[i][0],
            zorder=1,
        )

    # set axis limits with some margins
    ymin = 0.5 * np.nanmin([np.nanmin(m[:7]) for m in memory_usage_list])
    ymax = 1.05 * np.nanmax([np.nanmax(m[:7]) for m in memory_usage_list])

    # highlight the region with insufficient accuracy (relative error > 0.1) and add text annotation
    ax1.add_patch(
        Rectangle(
            (1e-1, ymin),
            xmax,
            ymax,
            hatch="//",
            alpha=0.5,
            edgecolor=red,
            facecolor="none",
            linestyle=":",
            zorder=-1,
        )
    )
    ax1.text(
        0.75,
        0.5,
        "Insufficient accuracy",
        color=red,
        horizontalalignment="center",
        verticalalignment="center",
        transform=ax1.transAxes,
        bbox=dict(facecolor="white", alpha=0.5, edgecolor="none"),
    )

    # legend1 = ax1.legend(loc="upper left")
    # ax1.add_artist(legend1)
    # # produce a legend with a cross-section of sizes from the scatter
    # handles, _ = scatter.legend_elements(prop="sizes", alpha=0.6)
    # labels = ppw[:, 0]
    # legend2 = ax1.legend(handles, labels, title="Points per wavelength", loc="lower right")

    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(ymin, ymax)
    ax1.set_ylabel("Peak Memory (GB)")
    ax1.set_xlabel("Relative error")
    ax1.grid(True, which="major", linestyle="--", linewidth=0.5)
    ax1.grid(True, which="minor", linestyle=":", linewidth=0.3, axis="y")

    legend1 = fig.legend(title="Solver", loc="outside upper center", bbox_to_anchor=(0.49, 0.89))
    fig.add_artist(legend1)
    # produce a legend with a cross-section of sizes from the scatter
    handles, _ = scatter.legend_elements(prop="sizes", alpha=0.6)
    labels = ppw[:, 0]
    legend2 = fig.legend(
        handles,
        labels,
        title="Points per wavelength",
        loc="outside lower center",
        bbox_to_anchor=(0.49, 0.1),
    )

    # Add text boxes with labels (a), (b), (c), ...
    labels = ["(a)", "(b)", "(c)", "(d)"]
    for i, ax in enumerate(axs.flat):
        ax.text(0.5, -0.15, labels[i], transform=ax.transAxes, ha="center")

    figname = filename  # .split(".txt", maxsplit=1)[0]
    plt.savefig(f"{figname}.png", bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.savefig(f"{figname}.pdf", bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.close("all")
