"""
Plot results for two simulation sizes
=====================================
Plot the results of the scalar freespace 2D example, showing relative error vs time for different solvers and simulation sizes.
The first subplot shows the results for a simulation size of 50x10 λ, and the second subplot shows the results for a simulation size of 200x100 λ.
The relative error is plotted on the x-axis and the simulation time (in seconds) is plotted on the y-axis.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc, rcParams
from matplotlib.patches import FancyArrowPatch, Rectangle
from typing import TypedDict


class PlotParams(TypedDict):
    """Settings used to lay out a multi-panel scalar-result figure."""

    example: str
    figsize: tuple[int, int]
    nrows: int
    ncols: int
    gridspec_kw: dict[str, float]


font = {"family": "sans-serif", "serif": ["Arial"], "size": 8}
rc("font", **font)
rcParams["mathtext.fontset"] = "cm"

# List of filenames to plot
filenames = [
    "logs/scalar_freespace_2D_50x10",
    "logs/scalar_freespace_2D_200x100",
]

idxs = 0  # index of the example to plot (0 for 50x10, 1 for 200x100)

# Define parameters for each example
params: PlotParams = {
    "example": "scalar_freespace_2D",
    "figsize": (10, 4),
    "nrows": 1,
    "ncols": 2,
    "gridspec_kw": {"hspace": 0.0, "wspace": 0.05},
}

fig, axs = plt.subplots(
    figsize=params["figsize"],
    nrows=params["nrows"],
    ncols=params["ncols"],
    sharex=False,
    gridspec_kw=params["gridspec_kw"],
)

fig.suptitle(f"(Scalar) Free-space propagation in 2D", y=1.2)

# set axis limits with some margins
xmin, xmax = 1, 0
ymin, ymax = 1.0e5, 0

for idx, filename in enumerate(filenames):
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

    # Replace solver names with more readable versions (and put CPU/GPU in parentheses)
    # (this is also the order in which the solver results are plotted, if needed later
    # for reference with odering in linetypes, markers, marker facecolors, etc.)
    solver = np.where(solver == "Meep CPU", "Meep (CPU)", solver)
    solver = np.where(solver == "kWave CPU", "k-Wave (CPU)", solver)
    solver = np.where(solver == "MacroMax CPU", "MacroMax (CPU)", solver)
    solver = np.where(solver == "WaveSim CPU", "WaveSim (CPU)", solver)
    solver = np.where(solver == "kWave GPU", "k-Wave (GPU)", solver)
    solver = np.where(solver == "MacroMax GPU", "MacroMax (GPU)", solver)
    solver = np.where(solver == "WaveSim GPU", "WaveSim (GPU)", solver)

    sim_time = [data[i, 2] for i in range(len(data))]
    sim_time = [sim_time[i].split("Time ", maxsplit=1)[-1] for i in range(len(sim_time))]
    sim_time = np.array([float(sim_time[i].split(" s", maxsplit=1)[0]) for i in range(len(sim_time))])
    sim_time = sim_time.reshape(len_, -1)

    iterations = [data[i, 3] for i in range(len(data))]
    iterations = np.array([float(iterations[i].split("Iterations ", maxsplit=1)[-1]) for i in range(len(iterations))])
    iterations = iterations.reshape(len_, -1)

    # # if params["example"] != "2d":
    # mae = [data[i, 4] for i in range(len(data))]
    # mae = np.array([float(mae[i].split("MAE ", maxsplit=1)[-1]) for i in range(len(mae))])
    # mae = mae.reshape(len_, -1)

    re = [data[i, 5] for i in range(len(data))]
    re = np.array([float(re[i].split("RE ", maxsplit=1)[-1]) for i in range(len(re))])
    re = re.reshape(len_, -1)

    # list of colours, linetypes, markers, marker facecolors for each solver
    c_meep = "#CCBB44"
    c_kwave = "#AA3377"
    c_macromax = "#4477AA"
    c_wavesim = "#228833"
    c_unfilled = "w"  # "none"
    c = [c_meep, c_kwave, c_macromax, c_wavesim, c_kwave, c_macromax, c_wavesim]
    linestyle = [":", ":", ":", ":", "-", "-", "-"]
    marker = ["*", "s", "o", "X", "s", "o", "X"]
    facecolors = [
        c_unfilled,
        c_unfilled,
        c_unfilled,
        c_unfilled,
        c_kwave,
        c_macromax,
        c_wavesim,
    ]  # keep CPU runs unfilled

    red = "#EE6677"

    # Plot(s): relative error vs time
    plot_y_list = [[sim_time, "simulation time"]]
    # idx = 0
    plot_y = sim_time

    ax = axs[idx]

    for i in range(num_solvers):
        # plot the line connecting the points for better visibility
        ax.loglog(re[:, i], plot_y[:, i], c=c[i], lw=0.5, ls=linestyle[i], zorder=0)

        # plot the scatter points with marker size proportional to points per wavelength ^ 1.5
        scatter = ax.scatter(
            re[:, i],
            plot_y[:, i],
            s=(ppw[:, i]) ** 1.2 if len_ > 8 else (ppw[:, i]) ** 1.5,
            color=c[i],
            marker=marker[i],
            lw=0.75,
            edgecolors=c[i],
            facecolors=facecolors[i],
            label=solver[0, i],
            zorder=1,
        )

    if idx == 0:
        # produce a legend with a cross-section of sizes from the scatter
        handles2, _ = scatter.legend_elements(prop="sizes", alpha=0.6, num=len(ppw[:, 0]))
        labels2 = ppw[:, 0]

    # set axis limits with some margins
    xmin = min(0.8 * np.nanmin(re), xmin)
    xmax = max(1.2 * np.nanmax(re), xmax)
    if np.nanmin(plot_y) >= 1e-5:
        ymin = min(0.8 * np.nanmin(plot_y), ymin)
    ymax = max(1.5 * np.nanmax(plot_y), ymax)

for i, ax in enumerate(axs):
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    if np.nanmax(re) > 1e-1:
        # highlight the region with insufficient accuracy (relative error high) and add text annotation
        ax.add_patch(
            Rectangle(
                (1e-1, ymin),  # (1e-1 if "mie" in filename else 1e-2, ymin),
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
        ax.text(
            0.81 if "mie" in filename else 0.93,
            0.15,
            "Insufficient\n accuracy",
            color=red,
            horizontalalignment="center",
            verticalalignment="center",
            transform=ax.transAxes,
            rotation="horizontal" if "mie" in filename else "vertical",
            bbox=dict(facecolor="white", alpha=0.5, edgecolor="none"),
        )

    x_low = 0.64
    x_high = 0.84
    y_low = 0.1
    y_high = 0.3

    # add arrows pointing to lower relative error and time to show the desired direction
    ax.add_patch(
        FancyArrowPatch((x_high, y_low), (x_low, y_low), mutation_scale=10, transform=ax.transAxes, color="black")
    )
    ax.text(
        (x_low + x_high) / 2,
        y_low - 0.03,
        "Lower error",
        horizontalalignment="center",
        verticalalignment="center",
        transform=ax.transAxes,
    )
    ax.add_patch(
        FancyArrowPatch((x_low, y_high), (x_low, y_low), mutation_scale=10, transform=ax.transAxes, color="black")
    )
    ax.text(
        x_low - 0.03,
        (y_low + y_high) / 2,
        "Lower time",
        horizontalalignment="center",
        verticalalignment="center",
        rotation=90,
        transform=ax.transAxes,
    )

    ax.set_xlabel("Relative Error")
    if i == 0:
        ax.set_ylabel("Time (s)")
        handles1, labels1 = ax.get_legend_handles_labels()
        ax.set_title(r"Simulation size: 50 $\times$ 10 $\lambda$")
    elif i == 1:
        ax.set_yticklabels([])
        ax.set_title(r"Simulation size: 200 $\times$ 100 $\lambda$")
    ax.grid(True, which="major", linestyle="--", linewidth=0.5)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.3, axis="y")


# Adding an empty legend entry so that the CPU and GPU labels of solvers are on the same row in the two legend columns
handles1.insert(4, plt.plot([], [], color=(0, 0, 0, 0), label=" ")[0])
labels1.insert(4, "")

# legend1 = fig.legend(handles1, labels1, title="Solver", loc="outside upper center", bbox_to_anchor=(0.5, 1.13), ncols=2)
legend1 = fig.legend(handles1, labels1, loc="outside upper center", bbox_to_anchor=(0.5, 1.14), ncols=2)
fig.add_artist(legend1)

# produce a legend with a cross-section of sizes from the scatter
# handles2, _ = scatter.legend_elements(prop="sizes", alpha=0.6, num=len(ppw[:, 0]))
# labels2 = ppw[:, 0]
legend2 = fig.legend(
    handles2,
    labels2,
    title="Points per\nwavelength",
    loc="outside upper center",
    bbox_to_anchor=(0.95, 0.895),
)
legend2.get_title().set_multialignment("center")

figname = f"logs/scalar_freespace_2D_time"

plt.savefig(f"{figname}.png", bbox_inches="tight", pad_inches=0.05, dpi=300)
plt.savefig(f"{figname}.pdf", bbox_inches="tight", pad_inches=0.05, dpi=300)
plt.close("all")
