"""
Figures 2, 4, and 6: Plot relative error vs time as a function of PPW
=====================================================================
Generate Figs. 2, 4, and 6 in the paper, which show the relative error vs time as a function of points per wavelength (PPW) for different solvers. The data is extracted from the log files generated during the benchmarking process. Each solver is represented with distinct markers and colors, with CPU runs having unfilled markers and dotted lines, while GPU runs have filled markers and continuous lines. The plots also highlight regions of insufficient accuracy and provide legends for solvers and PPW values.

Plot a single (sub)plot showing relative vs time for different solvers for one of the log files (*.txt) in the logs directory. The plot is saved in the same logs directory as a .pdf and .png file.
"""

# sphinx_gallery_thumbnail_path = "_static/fig_2_scalar_cylinder_time.png"

import numpy as np
from pathlib import Path
from typing import TypedDict
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib import rc, rcParams
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

font = {"family": "sans-serif", "serif": ["Arial"], "size": 8}
rc("font", **font)
rcParams["mathtext.fontset"] = "cm"

possible_solvers = [
    "Meep (CPU)",
    "TDMS (CPU)",
    "k-Wave (CPU)",
    "k-Wave (GPU)",
    "MacroMax (CPU)",
    "MacroMax (GPU)",
    "WaveSim (CPU)",
    "WaveSim (GPU)",
    "WaveSimPro (CPU)",
    "WaveSimPro (GPU)",
]

# for scalar, the solvers are Meep, k-Wave, MacroMax, WaveSim, WaveSimPro
# for vector, the solvers are Meep, TDMS, MacroMax, WaveSim, WaveSimPro
# plots should be possible with one or more solvers. each solver should have its own distinct marker and colour, and it should get that irrespective of the order in which the solvers are specified. CPU runs get unfilled markers and dotted lines, GPU filled and continuous lines. CPU and GPU runs of the same solver should have the same colour and markers, just that the line type and marker fill will be different.

markers = {
    "Meep (CPU)": "o",
    "TDMS (CPU)": "D",
    "k-Wave (CPU)": "D",  # "s",
    "k-Wave (GPU)": "D",  # "s",
    "MacroMax (CPU)": "P",
    "MacroMax (GPU)": "P",
    "WaveSim (CPU)": "X",
    "WaveSim (GPU)": "X",
    "WaveSimPro (CPU)": "*",
    "WaveSimPro (GPU)": "*",
}

colors = {
    "Meep (CPU)": "#EE6677",
    "TDMS (CPU)": "#AA3377",
    "k-Wave (CPU)": "#AA3377",  # "#CCBB44",
    "k-Wave (GPU)": "#AA3377",  # "#CCBB44",
    "MacroMax (CPU)": "#66CCEE",
    "MacroMax (GPU)": "#66CCEE",
    "WaveSim (CPU)": "#4477AA",
    "WaveSim (GPU)": "#4477AA",
    "WaveSimPro (CPU)": "#228833",
    "WaveSimPro (GPU)": "#228833",
}

# grey to mark the region of insufficient accuracy
grey = "#BBBBBB"


# Typical log file format:
# Solver WaveSim CPU; sim size (24.0, 24.0); ppw 3; pixel size 0.333; Time 0.33 s; Iterations 142; MAE 1.80e-02; RE 7.82e-02; Times [0.3775, 0.3287, 0.3267, 0.3308, 0.3253]
# Load solver name, sim size (needed for (sub)title for some benchmarks), ppw, time, MAE and RE. Load the log file and extract the data for plotting
benchmarks = ["scalar_freespace_2D_50_10", "scalar_freespace_2D_200_10", "scalar_cylinder", "vector_mie"]
titles = {
    "scalar_freespace_2D_50_10": r"(Scalar) Free-space propagation in 2D (50$\lambda$x10$\lambda$)",
    "scalar_freespace_2D_200_10": r"(Scalar) Free-space propagation in 2D (200$\lambda$x10$\lambda$)",
    "scalar_cylinder": "(Scalar) Scattering of a plane wave by a cylinder (2D)",
    "vector_mie": "(Vector) Scattering of a plane wave by a sphere (3D)",
}
log_dir = Path(__file__).parent.parent / "logs"

for benchmark in benchmarks:
    log_file = log_dir / f"{benchmark}.txt"
    if not log_file.exists():
        print(f"Log file {log_file} does not exist. Skipping benchmark {benchmark}.")
        continue

    # Load the log file and extract the data for plotting
    data = defaultdict(list)
    with open(log_file, "r") as f:
        for line in f:
            if line.startswith("Solver"):
                parts = line.split(";")
                solver = parts[0].split("Solver ")[1]
                if "CPU" in solver:
                    solver = solver.replace("CPU", "(CPU)")
                elif "GPU" in solver:
                    solver = solver.replace("GPU", "(GPU)")
                if "kWavePython" in solver:
                    solver = solver.replace("kWavePython", "k-Wave")
                elif "kWave" in solver:
                    solver = solver.replace("kWave", "k-Wave")
                ppw = int(parts[2].split(" ppw ")[1])
                # only plot up to ppw 40 for freespace benchmarks
                if "freespace" in benchmark and ppw > 40:
                    continue
                time = float(parts[4].split(" Time ")[1].split(" s")[0])
                mae = float(parts[6].split(" MAE ")[1])
                re = float(
                    parts[7].split(" RE ")[1]
                )  # float(line.split(" RE ")[1].split("; ")[0]) # (option without parts, just directly using split on the line)
                iterations = int(parts[5].split(" Iterations ")[1])
                data[solver].append((time, mae, re, ppw, iterations))

    min_re, max_re = 1.0, 1.0
    min_time, max_time = 1.0, 1.0
    previous_ppws = [None]

    # Plotting
    fig = plt.figure(figsize=(5, 4), dpi=300)
    # plot only the solver that are in the list possible_solvers
    for solver, values in data.items():
        if solver not in possible_solvers:
            continue
        times, maes, res, ppws, iterations = zip(*values)
        # if solver is TDMS, divide time by 4
        if "TDMS" in solver:
            times = [t / 4 for t in times]
        # If solver is k-Wave, remove the time after steady-state
        if "k-Wave" in solver:
            num_periods_record = (
                12  # number of extra periods to record beyond steady state (to get the frequency domain solution)
            )
            PPP = ppw / 0.3  # points per period (default cfl = 0.3)
            iterations_extra = num_periods_record * PPP
            total_iterations = np.array(iterations) + iterations_extra
            # times is actually for total iterations. Compute for just iterations (without the extra iterations) by scaling the time by the ratio of iterations to total_iterations
            times = np.array(times) * (np.array(iterations) / total_iterations)

        if len(ppws) > len(previous_ppws):
            previous_ppws = ppws

        min_re = np.minimum(min_re, np.nanmin(res))
        max_re = np.maximum(max_re, np.nanmax(res))
        min_time = np.minimum(min_time, np.nanmin(times))
        max_time = np.maximum(max_time, np.nanmax(times))

        # plot the line connecting the points for better visibility
        plt.loglog(res, times, c=colors[solver], lw=0.5, ls="--" if "CPU" in solver else "-", zorder=0)

        # plot the scatter points with marker size proportional to points per wavelength ^ 1.5
        scatter = plt.scatter(
            res,
            times,
            # s=[(ppw**1.5) * 10 for ppw in ppws],
            s=[
                (ppw) if len(ppws) > 15 else (ppw**1.2) for ppw in ppws
            ],  # if there are more than 15 points, reduce the marker size to avoid clutter
            color=colors[solver],
            marker=markers[solver],
            lw=0.5,
            edgecolors=colors[solver],
            facecolors="w" if "CPU" in solver else colors[solver],
            label=solver,
            zorder=1,
        )

    handles1, labels1 = plt.gca().get_legend_handles_labels()

    xmin, xmax = 0.8 * min_re, 1.2 * max_re
    ymin, ymax = 0.8 * min_time, 1.5 * max_time
    if "scalar_freespace" in benchmark:
        xmin = min(7e-9, 1e-9)  # 1e-9
        xmax = 1.2
        ymin = min(1e-2, 6e-2)  # 2e-2
        ymax = max(5e2, 8e3)  # 8e3

    # highlight the region with insufficient accuracy (relative error high) and add text annotation
    # if np.nanmax(res) > 1e-1:
    plt.gca().add_patch(
        Rectangle(
            (1e-1, ymin),
            xmax,
            ymax,
            hatch="//",
            alpha=0.5,
            edgecolor=grey,
            facecolor="none",
            linestyle=":",
            zorder=-1,
        )
    )
    plt.text(
        0.93 if "freespace" in benchmark else 0.81,
        0.3 if "freespace" in benchmark else 0.4,
        "Insufficient\n Accuracy",
        color=grey,
        horizontalalignment="center",
        verticalalignment="center",
        transform=plt.gca().transAxes,
        rotation="vertical" if "freespace" in benchmark else "horizontal",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.2),
    )

    # add arrows pointing to lower relative error and time to show the desired direction
    x_low = 0.75
    x_high = 0.95
    y_low = 0.1
    y_high = 0.3
    plt.gca().add_patch(
        FancyArrowPatch(
            (x_high, y_low), (x_low, y_low), mutation_scale=10, transform=plt.gca().transAxes, color="black"
        )
    )
    plt.gca().add_patch(
        FancyArrowPatch(
            (x_low, y_high), (x_low, y_low), mutation_scale=10, transform=plt.gca().transAxes, color="black"
        )
    )
    plt.text(
        (x_low + x_high) / 2,
        y_low - 0.03,
        "Lower error",
        horizontalalignment="center",
        verticalalignment="center",
        transform=plt.gca().transAxes,
    )
    plt.text(
        x_low - 0.03,
        (y_low + y_high) / 2,
        "Lower time",
        horizontalalignment="center",
        verticalalignment="center",
        transform=plt.gca().transAxes,
        rotation=90,
    )

    plt.xlim(xmin, xmax)
    plt.ylim(ymin, ymax)

    plt.xlabel("Relative Error")
    plt.ylabel("Time (s)")
    plt.minorticks_on()
    plt.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.7)
    plt.grid(True, which="minor", linestyle=":", linewidth=0.3, alpha=0.5, axis="y")

    # if freespace_2D_200_10, leave of the ylabel and yticklabels.
    if benchmark == "scalar_freespace_2D_200_10":
        plt.ylabel("")
        plt.yticks([])

    # In the legend, we want to have the CPU and GPU labels of the same solver on the same row. To achieve this, we can create a custom legend with two columns, where the first column contains the CPU solvers and the second column contains the GPU solvers. We can use the `ncol` parameter of `plt.legend()` to specify the number of columns in the legend.
    # The order of the solvers in the legend should be: 1st column: All CPU variants in the order of WaveSim, WaveSimPro, MacroMax, k-Wave (scalar), Meep; 2nd column: WaveSim, WaveSimPro, MacroMax, k-Wave (scalar), TDMS (vector).
    # Create a custom legend with two columns. Modify order of solvers in the legend.
    solvers_col1 = [
        "WaveSim (CPU)",
        "WaveSimPro (CPU)",
        "MacroMax (CPU)",
        "k-Wave (CPU)" if "scalar" in benchmark else None,
        "Meep (CPU)",
    ]
    solvers_col2 = [
        "WaveSim (GPU)",
        "WaveSimPro (GPU)",
        "MacroMax (GPU)",
        "k-Wave (GPU)" if "scalar" in benchmark else "TDMS (CPU)",
    ]
    handles2 = []
    labels2 = []
    for solver in solvers_col1:
        if solver in possible_solvers and solver in data:
            handles2.append(
                plt.Line2D(
                    [0],
                    [0],
                    color=colors[solver],
                    marker=markers[solver],
                    lw=0,
                    markerfacecolor="w" if "CPU" in solver else colors[solver],
                    markeredgewidth=0.75,
                    markersize=5,
                )
            )
            labels2.append(solver)
    for solver in solvers_col2:
        if solver in possible_solvers and solver in data:
            handles2.append(
                plt.Line2D(
                    [0],
                    [0],
                    color=colors[solver],
                    marker=markers[solver],
                    lw=0,
                    markerfacecolor="w" if "CPU" in solver else colors[solver],
                    markeredgewidth=0.75,
                    markersize=5,
                )
            )
            labels2.append(solver)

    if "scalar" in benchmark:
        if len(possible_solvers) <= 6:
            bbox_y = 1.05
        elif len(possible_solvers) <= 8:
            bbox_y = 1.09
        else:
            bbox_y = 1.13
    elif "vector" in benchmark:
        if len(possible_solvers) <= 6:
            bbox_y = 1.05
        elif len(possible_solvers) <= 8:
            bbox_y = 1.05
        else:
            bbox_y = 1.09

    legend2 = fig.legend(
        handles=handles2,
        labels=labels2,
        loc="outside upper center",
        ncol=2,
        columnspacing=1.0,
        bbox_to_anchor=(0.5, bbox_y),
        facecolor="none",
    )

    for text in legend2.get_texts():
        label = text.get_text()
        if "GPU" not in label:
            continue
        prefix, _, suffix = label.partition("GPU")
        regular_font = text.get_fontproperties()
        bold_font = regular_font.copy()
        bold_font.set_weight("bold")
        rich_label = HPacker(
            children=[
                TextArea(prefix, textprops={"fontproperties": regular_font}),
                TextArea("GPU", textprops={"fontproperties": bold_font}),
                TextArea(suffix, textprops={"fontproperties": regular_font}),
            ],
            align="baseline",
            pad=0,
            sep=0,
        )
        fig.add_artist(
            AnnotationBbox(
                rich_label,
                (0, 0),
                xycoords=lambda renderer, text=text: text.get_window_extent(renderer),
                box_alignment=(0, 0),
                frameon=False,
                pad=0,
                zorder=legend2.get_zorder() + 1,
            )
        )
        text.set_alpha(0)

    # if freespace_2D_50_10, leave out the ppw legend.
    if benchmark != "scalar_freespace_2D_50_10":
        # produce a legend with a cross-section of sizes from the scatter. Scatter symbol should always be a filled circle
        handles3, _ = scatter.legend_elements(prop="sizes", alpha=0.6, num=len(previous_ppws))
        labels3 = [f"{ppw}" for ppw in previous_ppws]
        legend3 = fig.legend(
            handles3,
            labels3,
            title="Points per\nwavelength",
            loc="outside upper center",
            bbox_to_anchor=(1.04 if "freespace" in benchmark else 0.995, 0.895),
            ncol=2 if len(previous_ppws) > 13 else 1,
        )
        legend3.get_title().set_multialignment("center")

    # Save the plot
    if benchmark == "scalar_cylinder":
        fignum = "2"
    elif benchmark == "scalar_freespace_2D_50_10":
        fignum = "4a"
    elif benchmark == "scalar_freespace_2D_200_10":
        fignum = "4b"
    elif benchmark == "vector_mie":
        fignum = "6"
    figname = log_dir / f"fig_{fignum}_{benchmark}_time"
    plt.savefig(f"{figname}.pdf", bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.savefig(f"{figname}.png", bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.close()
