"""
Plot the results of the scalar examples
=======================================
Plot the results of the scalar examples, showing relative error vs time/memory for different solvers.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc, rcParams
from matplotlib.patches import FancyArrowPatch, Rectangle
from typing import TypedDict


class PlotParams(TypedDict):
    """Settings used to lay out one scalar-result figure."""

    example: str
    figsize: tuple[int, int]
    nrows: int
    ncols: int
    gridspec_kw: dict[str, float]


font = {"family": "sans-serif", "serif": ["Arial"], "size": 8}
rc("font", **font)
rcParams["mathtext.fontset"] = "cm"

# Set to True to plot memory usage, False to skip plotting [to plot memory usage, the accuracy and time data must also be available in the logs]
plot_memory = False

# List of filenames to plot
filenames = [
    "logs/scalar_freespace_1D",
    "logs/scalar_freespace_2D",
    "logs/scalar_cylinder",
]
idxs = 1  # Index/indices of the example(s) to plot

# Define parameters for each example
params_freespace_1d: PlotParams = {
    "example": "scalar_freespace_1D",
    "figsize": (5, 4),
    "nrows": 1,
    "ncols": 1,
    "gridspec_kw": {"hspace": 0.0, "wspace": 0.2},
}
params_freespace_2d: PlotParams = {**params_freespace_1d, "example": "scalar_freespace_2D"}
params_scalar_cylinder: PlotParams = {**params_freespace_1d, "example": "scalar_cylinder"}

params_list: list[PlotParams] = [params_freespace_1d, params_freespace_2d, params_scalar_cylinder]

for params, filename in zip([params_list[idxs]], [filenames[idxs]]):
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

    # indices of solvers to plot (0: Meep CPU, 1: k-Wave CPU, 2: MacroMax CPU, 3: WaveSim CPU, 4: k-Wave GPU, 5: MacroMax GPU, 6: WaveSim GPU)
    plot_solvers = [0, 1, 3, 4, 6]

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

    if plot_memory:
        mem_filenames = [
            f"{filename}_memory_Meep_CPU",
            f"{filename}_memory_kWave_CPU",
            f"{filename}_memory_MacroMax_CPU",
            f"{filename}_memory_WaveSim_CPU",
            f"{filename}_memory_kWave_GPU",
            f"{filename}_memory_MacroMax_GPU",
            f"{filename}_memory_WaveSim_GPU",
        ]

        assert num_solvers == len(mem_filenames)
        pixel_size_list: list = [None] * num_solvers
        solver_list: list = [None] * num_solvers
        memory_usage_by_solver: list[np.ndarray] = []

        for idx, mem_filename in enumerate(mem_filenames):
            data = np.loadtxt(f"{mem_filename}.txt", dtype=str, delimiter=";")

            pixel_size = [data[i, 2] for i in range(len(data))]
            pixel_size = np.array(
                [float(pixel_size[i].split("pixel size ", maxsplit=1)[-1]) for i in range(len(pixel_size))]
            )
            pixel_size_list[idx] = pixel_size

            memory_usage_list = [data[i, 5] for i in range(len(data))]
            memory_usage_list = [
                memory_usage_list[i].split("peak memory ", maxsplit=1)[-1] for i in range(len(memory_usage_list))
            ]
            memory_usage_list = np.array(
                [float(memory_usage_list[i].split(" GB", maxsplit=1)[0]) for i in range(len(memory_usage_list))]
            )
            memory_usage_by_solver.append(memory_usage_list[:len_])

            if idx == 0:
                max_memory = data[0, 6]
                max_memory = max_memory.split("max memory ", maxsplit=1)[-1]
                max_memory = float(max_memory.split(" GB", maxsplit=1)[0])
        memory_usage = np.array(memory_usage_by_solver).T  # shape (len_, num_solvers)

        if np.nanmin(memory_usage) < 1.0e-3:
            memory_usage = memory_usage * 1024  # convert to MB if below 1 GB
            memory_units = "MB"
        else:
            memory_units = "GB"
    else:
        memory_usage = None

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

    # Two plots: relative error vs time and relative error vs memory usage
    if plot_memory:
        assert memory_usage is not None
        plot_y_list = [(sim_time, "simulation time"), (memory_usage, "peak memory usage")]
    else:
        plot_y_list = [(sim_time, "simulation time")]

    for idx, (plot_y, title) in enumerate(plot_y_list):
        # First plot: relative error vs time
        if plot_y is sim_time:
            figname = f"{filename}_time"
        # Second plot: relative error vs memory usage
        elif plot_y is memory_usage:
            figname = f"{filename}_memory"

        fig, axs = plt.subplots(
            figsize=params["figsize"],
            nrows=params["nrows"],
            ncols=params["ncols"],
            sharex=False,
            gridspec_kw=params["gridspec_kw"],
        )
        if params["example"] == "scalar_freespace_1d":
            fig.suptitle(f"(Scalar) Free-space propagation in 1D \n({title})", y=1.2)
        elif params["example"] == "scalar_freespace_2d":
            fig.suptitle(f"(Scalar) Free-space propagation in 2D \n({title})", y=1.2)
        elif params["example"] == "scalar_mie":
            fig.suptitle(f"(Scalar) Scattering of a plane wave by a homogeneous cylinder\n({title})", y=1.2)
        else:
            fig.suptitle(f"({params["example"]}) \n({title})", y=1.2)
        axs = axs

        # for i in range(num_solvers):
        for i in plot_solvers:
            # plot the line connecting the points for better visibility
            axs.loglog(re[:, i], plot_y[:, i], c=c[i], lw=0.5, ls=linestyle[i], zorder=0)

            # plot the scatter points with marker size proportional to points per wavelength ^ 1.5
            scatter = axs.scatter(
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

        handles1, labels1 = axs.get_legend_handles_labels()

        # # plot expected (theoretical) curves
        # figname += "_theoretical"
        # dx = pixel_size[:, 0]  # spatial step size
        # dt = dx / 2  # time step size (CFL condition)

        # # accuracy is O(Δt^2 Δx^2) for FDTD (Meep)
        # accuracy_fdtd = dx**2 * dt**2
        # # accuracy is O(Δx^2) for PSTD (k-Wave)
        # accuracy_pstd = dx**2

        # n = 24 * ppw[:, 2]  # number of voxels in each dimension
        # d = 1 if params["example"] == "scalar_freespace_1d" else 2  # dimensions

        # ms = 3  # marker size for theoretical curves
        # lw = 0.5  # linewidth for theoretical curves

        # if idx == 0:  # error (x axis) vs time (y axis)
        #     # complexity is O(N^(D+1)) for FDTD (Meep)
        #     complexity_fdtd = n ** (d + 1)

        #     # complexity is O(N^DlogN) PSTD (k-Wave) and MBS (MacroMax and WaveSim)
        #     complexity_nlogn = n**d * np.log(n**d)

        #     time_scaling_pstd = n ** (d + 1) * np.log(n**d)

        #     # FDTD, Meep
        #     axs.loglog(
        #         accuracy_fdtd / accuracy_fdtd[-1] * re[-1, 0],  # scale to match the last data point
        #         complexity_fdtd / complexity_fdtd[-1] * sim_time[-1, 0],  # scale to match the last data point
        #         c="#BBBBBB",
        #         ls=linestyle[0],
        #         marker=marker[0],
        #         ms=ms,
        #         lw=lw,
        #         label=r"$\mathcal{O}(\Delta t^2 \Delta x^2)$ vs. $\mathcal{O}(N^4)$",
        #         zorder=0,
        #     )

        #     # PSTD, k-Wave, CPU
        #     axs.loglog(
        #         accuracy_pstd / accuracy_pstd[-1] * re[-1, 1],  # scale to match the last data
        #         complexity_nlogn / complexity_nlogn[-1] * sim_time[-1, 1],  # scale to match the last data point
        #         # time_scaling_pstd / time_scaling_pstd[-1] * sim_time[-1, 1],  # scale to match the last data point
        #         c="#BBBBBB",
        #         ls=linestyle[1],
        #         marker=marker[1],
        #         ms=ms,
        #         lw=lw,
        #         label=r"$\mathcal{O}(NlogN)$",
        #         zorder=0,
        #     )

        #     # MBS, MacroMax and WaveSim, CPU
        #     for i in [3]:  # MacroMax and WaveSim (CPU)
        #         axs.loglog(
        #             re[:, i] * np.ones_like(complexity_nlogn),
        #             complexity_nlogn / complexity_nlogn[-1] * sim_time[-1, i],  # scale to match the last data point
        #             c="#BBBBBB",
        #             ls=linestyle[i],
        #             marker=marker[i],
        #             ms=ms,
        #             lw=lw,
        #             label=r"$\mathcal{O}(NlogN)$",
        #             zorder=0,
        #         )

        # set axis limits with some margins
        xmin, xmax = 0.8 * np.nanmin(re), 1.2 * np.nanmax(re)
        ymin, ymax = 0.8 * np.nanmin(plot_y), 1.5 * np.nanmax(plot_y)

        if np.nanmax(re) > 1e-1:
            # highlight the region with insufficient accuracy (relative error high) and add text annotation
            axs.add_patch(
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
            axs.text(
                0.81 if "mie" in filename else 0.93,
                0.5,
                "Insufficient\n accuracy",
                color=red,
                horizontalalignment="center",
                verticalalignment="center",
                transform=axs.transAxes,
                rotation="horizontal" if "mie" in filename else "vertical",
                bbox=dict(facecolor="white", alpha=0.5, edgecolor="none"),
            )

        x_low = 0.7
        x_high = 0.9
        y_low = 0.2
        y_high = 0.4

        # add arrows pointing to lower relative error and time to show the desired direction
        axs.add_patch(
            FancyArrowPatch((x_high, y_low), (x_low, y_low), mutation_scale=10, transform=axs.transAxes, color="black")
        )
        axs.text(
            (x_low + x_high) / 2,
            y_low - 0.03,
            "Lower error",
            horizontalalignment="center",
            verticalalignment="center",
            transform=axs.transAxes,
        )
        axs.add_patch(
            FancyArrowPatch((x_low, y_high), (x_low, y_low), mutation_scale=10, transform=axs.transAxes, color="black")
        )
        axs.text(
            x_low - 0.03,
            (y_low + y_high) / 2,
            "Lower time",
            horizontalalignment="center",
            verticalalignment="center",
            rotation=90,
            transform=axs.transAxes,
        )

        axs.set_xlim(xmin, xmax)
        axs.set_ylim(ymin, ymax)
        axs.set_xlabel("Relative Error")
        # First plot: relative error vs time
        if plot_y is sim_time:
            axs.set_ylabel("Time (s)")
        # Second plot: relative error vs memory usage
        elif plot_y is memory_usage:
            axs.set_ylabel(f"Peak Memory ({memory_units})")
            plt.minorticks_on()
        axs.grid(True, which="major", linestyle="--", linewidth=0.5)
        axs.grid(True, which="minor", linestyle=":", linewidth=0.3, axis="y")

        # Adding an empty legend entry so that the CPU and GPU labels of solvers are on the same row in the two legend columns
        handles1.insert(4, plt.plot([], [], color=(0, 0, 0, 0), label=" ")[0])
        labels1.insert(4, "")

        # legend1 = fig.legend(handles1, labels1, title="Solver", loc="outside upper center", bbox_to_anchor=(0.5, 1.13), ncols=2)
        legend1 = fig.legend(handles1, labels1, loc="outside upper center", bbox_to_anchor=(0.5, 1.09), ncols=2)
        fig.add_artist(legend1)

        # produce a legend with a cross-section of sizes from the scatter
        handles2, _ = scatter.legend_elements(prop="sizes", alpha=0.6, num=len(ppw[:, 0]))
        labels2 = ppw[:, 0]
        legend2 = fig.legend(
            handles2,
            labels2,
            title="Points per\nwavelength",
            loc="outside upper center",
            bbox_to_anchor=(0.995, 0.895),
        )
        legend2.get_title().set_multialignment("center")

        plt.savefig(f"{figname}.png", bbox_inches="tight", pad_inches=0.05, dpi=300)
        plt.savefig(f"{figname}.pdf", bbox_inches="tight", pad_inches=0.05, dpi=300)
        plt.close("all")
