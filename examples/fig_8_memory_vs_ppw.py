import argparse
import csv
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.ticker import MaxNLocator, ScalarFormatter, StrMethodFormatter

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

MEMORY_LOG_SUFFIXES = {
    "Meep CPU": "Meep_CPU",
    "TDMS CPU": "TDMS_CPU",
    "kWave CPU": "kWave_CPU",
    "kWavePython CPU": "kWavePython_CPU",
    "MacroMax CPU": "MacroMax_CPU",
    "WaveSim CPU": "WaveSim_CPU",
    "WaveSimPro CPU": "WaveSimPro_CPU",
    "kWave GPU": "kWave_GPU",
    "kWavePython GPU": "kWavePython_GPU",
    "MacroMax GPU": "MacroMax_GPU",
    "WaveSim GPU": "WaveSim_GPU",
    "WaveSimPro GPU": "WaveSimPro_GPU",
}

# STYLES = {
#     "Meep CPU": ("Meep (CPU)", "#CCBB44", "*", ":", "white"),
#     "TDMS CPU": ("TDMS (CPU)", "#AA3377", "s", ":", "white"),
#     "kWave CPU": ("k-Wave (CPU)", "#AA3377", "s", ":", "white"),
#     "MacroMax CPU": ("MacroMax (CPU)", "#4477AA", "o", ":", "white"),
#     "WaveSim CPU": ("WaveSim (CPU)", "#228833", "X", ":", "white"),
#     "kWave GPU": ("k-Wave (GPU)", "#AA3377", "s", "-", "#AA3377"),
#     "MacroMax GPU": ("MacroMax (GPU)", "#4477AA", "o", "-", "#4477AA"),
#     "WaveSim GPU": ("WaveSim (GPU)", "#228833", "X", "-", "#228833"),
# }


STYLES = {
    "Meep CPU": ("Meep (CPU)", "#EE6677", "o", ":", False),
    "TDMS CPU": ("TDMS (CPU)", "#AA3377", "D", ":", False),
    "kWave CPU": ("k-Wave (CPU)", "#AA3377", "D", ":", False),
    "kWavePython CPU": ("k-Wave (CPU)", "#AA3377", "D", ":", False),
    "MacroMax CPU": ("MacroMax (CPU)", "#66CCEE", "P", ":", False),
    "WaveSim CPU": ("WaveSim (CPU)", "#4477AA", "X", ":", False),
    "WaveSimPro CPU": ("WaveSimPro (CPU)", "#228833", "*", ":", False),
    "kWave GPU": ("k-Wave (GPU)", "#AA3377", "D", "-", True),
    "kWavePython GPU": ("k-Wave (GPU)", "#AA3377", "D", "-", True),
    "MacroMax GPU": ("MacroMax (GPU)", "#66CCEE", "P", "-", True),
    "WaveSim GPU": ("WaveSim (GPU)", "#4477AA", "X", "-", True),
    "WaveSimPro GPU": ("WaveSimPro (GPU)", "#228833", "*", "-", True),
}

SOLVER_ORDER = [
    "Meep CPU",
    "TDMS CPU",
    "kWave CPU",
    "kWavePython CPU",
    "MacroMax CPU",
    "WaveSim CPU",
    "WaveSimPro CPU",
    "kWave GPU",
    "kWavePython GPU",
    "MacroMax GPU",
    "WaveSim GPU",
    "WaveSimPro GPU",
]


def number_after(fields, label):
    """Find the first number after a label in the row's fields."""
    pattern = re.compile(rf"\b{re.escape(label)}\b\s*[:=]?\s*({NUMBER})", re.IGNORECASE)
    for field in fields:
        match = pattern.search(field)
        if match:
            return float(match.group(1))
    return None


def read_main_log(path):
    """Read solver, pixel size, and relative error from the main log."""
    runs = {}
    with path.open(newline="") as log_file:
        for row_number, fields in enumerate(csv.reader(log_file, delimiter=";"), start=1):
            solver_field = next(
                (field for field in fields if re.match(r"^\s*Solver\s+", field, re.IGNORECASE)),
                None,
            )
            if solver_field is None:
                continue

            solver = re.sub(r"^\s*Solver\s+", "", solver_field, count=1, flags=re.IGNORECASE).strip()
            pixel_size = number_after(fields, "pixel size")
            error = number_after(fields, "RE")

            if pixel_size is None or error is None:
                warnings.warn(f"Skipping row {row_number} in {path}: missing pixel size or RE.")
                continue

            runs.setdefault(solver, []).append((pixel_size, error))

    return runs


def read_memory_log(path):
    """Read pixel size and peak memory (in GiB) from a per-solver memory log."""
    memory_by_pixel_size = []
    with path.open(newline="") as log_file:
        for row_number, fields in enumerate(csv.reader(log_file, delimiter=";"), start=1):
            pixel_size = number_after(fields, "pixel size")
            memory = number_after(fields, "peak memory")

            if pixel_size is None or memory is None:
                warnings.warn(f"Skipping row {row_number} in {path}: missing pixel size or peak memory.")
                continue

            memory_by_pixel_size.append((pixel_size, memory))

    return memory_by_pixel_size


def example_title(filename):
    lower_filename = filename.lower()
    if "vector" in lower_filename and "mie" in lower_filename:
        return "(Vector) Scattering of a plane wave by a sphere (3D)"
    if "scalar" in lower_filename and ("cylinder" in lower_filename or "mie" in lower_filename):
        return "(Scalar) Scattering of a plane wave by a cylinder (2D)"
    if "scalar" in lower_filename and "freespace" in lower_filename:
        dimension = "1D" if "1d" in lower_filename else "2D"
        if "50" in lower_filename and "10" in lower_filename:
            return r"(Scalar) Free-space propagation in 2D (50$\lambda$x10$\lambda$)"
        elif "200" in lower_filename and "10" in lower_filename:
            return r"(Scalar) Free-space propagation in 2D (200$\lambda$x10$\lambda$)"
        else:
            return f"(Scalar) Free-space propagation in {dimension}"
    return filename.rsplit("/", maxsplit=1)[-1].replace("_", " ")


def main():
    parser = argparse.ArgumentParser(
        description="Plot peak memory against PPW and mark the first PPW below an error threshold."
    )
    parser.add_argument(
        "filenames",
        nargs="*",
        default=["logs/vector_mie"],
        help="Main log filename bases (without .txt); defaults to logs/vector_mie",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Relative-error threshold (default: 0.1, or 10%%)",
    )
    args = parser.parse_args()

    for filename in args.filenames:
        main_path = Path(f"{filename}.txt")
        runs = read_main_log(main_path)
        plotted_runs = []

        for solver, solver_runs in runs.items():
            suffix = MEMORY_LOG_SUFFIXES.get(solver)
            if suffix is None:
                warnings.warn(f"No memory-log mapping for solver {solver!r}; skipping it.")
                continue

            memory_path = Path(f"{filename}_memory_{suffix}.txt")
            if not memory_path.exists():
                warnings.warn(f"Memory log not found: {memory_path}; skipping {solver}.")
                continue

            memory_records = read_memory_log(memory_path)
            for pixel_size, error in solver_runs:
                match = next(
                    (
                        memory
                        for memory_pixel_size, memory in memory_records
                        if np.isclose(memory_pixel_size, pixel_size, rtol=1e-9, atol=0)
                    ),
                    None,
                )
                if match is None:
                    warnings.warn(f"No memory record for {solver} at pixel size {pixel_size:g} in {memory_path}.")
                    continue

                # The plotting scripts use wavelength = 1.0.
                ppw = int(round(1.0 / pixel_size))
                plotted_runs.append((solver, ppw, match, error))

        if not plotted_runs:
            warnings.warn(f"No matching accuracy and memory records found for {main_path}.")
            continue

        memory_unit = "MiB" if min(run[2] for run in plotted_runs) < 1e-3 else "GiB"
        memory_scale = 1024 if memory_unit == "MiB" else 1

        fig, ax = plt.subplots(figsize=(5, 4))
        yscale_log = False  # Set to True if you want a logarithmic scale for the y-axis

        ordered_solvers = [solver for solver in SOLVER_ORDER if solver in runs]

        # Preserve any unexpected solver names after the standard order.
        ordered_solvers.extend(solver for solver in runs if solver not in ordered_solvers)

        xmin, xmax = (
            min(run[1] for run in plotted_runs) - 1,
            max(run[1] for run in plotted_runs) + 1,
        )
        if yscale_log:
            ymin, ymax = (
                min(run[2] * memory_scale for run in plotted_runs) / 1.2,
                max(run[2] * memory_scale for run in plotted_runs) * 1.2,
            )

        for solver in ordered_solvers:
            points = sorted(
                (run for run in plotted_runs if run[0] == solver),
                key=lambda run: run[1],
            )
            if not points:
                continue

            (
                display_name,
                color,
                marker,
                linestyle,
                markerfacecolor,
            ) = STYLES.get(solver, (solver, "#666666", "o", "-", "white"))

            ppw_values = [point[1] for point in points]
            memory_values = [point[2] * memory_scale for point in points]
            ax.plot(
                ppw_values,
                memory_values,
                color=color,
                linestyle=linestyle,
                linewidth=0.75,
                marker=marker,
                markersize=5,
                markerfacecolor=color if markerfacecolor else "white",
                markeredgecolor=color,
                label=display_name,
            )
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.ticklabel_format(axis="y", style="plain")
            if yscale_log:
                ax.set_yticks([1, 10, 100, 1000])
                ax.set_yticklabels(["1", "10", "100", "1000"])

            qualifying = [point for point in points if point[3] < args.threshold]

            edgecolors = "black"
            linewidths = 1.0
            s = 30
            zorder = 10

            if qualifying:
                first = min(qualifying, key=lambda point: point[1])
                ax.scatter(
                    first[1],
                    first[2] * memory_scale,
                    marker=marker,
                    facecolors=color if markerfacecolor else "none",
                    edgecolors=edgecolors,
                    linewidths=linewidths,
                    s=s,
                    zorder=zorder,
                )
            else:
                # If no points meet the threshold, extrapolate the first point below the threshold using linear interpolation.
                ppws = np.array([point[1] for point in points])[-5:]
                errors = np.array([point[3] for point in points])[-5:]
                memories = np.array([point[2] * memory_scale for point in points])[-5:]

                # Fit a linear model to the log of the errors vs. ppw.
                coeffs_ppw = np.polyfit(ppws, np.log(errors), 1)
                # Calculate the ppw at which the error would reach the threshold.
                extrapolated_ppw = np.ceil((np.log(args.threshold) - coeffs_ppw[1]) / coeffs_ppw[0])

                # Fit a linear model to the log of the ppw vs. memory.
                coeffs = np.polyfit(memories, np.log(ppws), 1)
                # Calculate the time at which the error would reach the threshold.
                extrapolated_memory = (np.log(extrapolated_ppw) - coeffs[1]) / coeffs[0]

                print(
                    f"Extrapolated memory for {display_name} in {main_path}: {extrapolated_memory:.5g} {memory_unit} at ppw {extrapolated_ppw:.3f}"
                )
                ax.scatter(
                    extrapolated_ppw,
                    extrapolated_memory,
                    marker=marker,
                    facecolors=color if markerfacecolor else "none",
                    edgecolors=edgecolors,
                    linewidths=linewidths,
                    s=s,
                    zorder=zorder,
                )
                plt.text(
                    extrapolated_ppw,
                    0.9 * extrapolated_memory if yscale_log else extrapolated_memory - 1,
                    f"Extrapolated\n({display_name.split()[0]})",
                    fontsize=6,
                    ha="center",
                    va="top",
                    color="black",
                )
                xmin, xmax = (
                    min(xmin, min(point[1] for point in points) - 1),
                    max(xmax, extrapolated_ppw + 1),
                )
                if yscale_log:
                    ymin, ymax = (
                        min(ymin, min(point[2] * memory_scale for point in points) / 1.2),
                        max(ymax, extrapolated_memory * 1.2),
                    )

        ax.set_xlim(xmin, xmax)
        if yscale_log:
            ax.set_yscale("log")
            ax.set_ylim(ymin, ymax)
        threshold_percent = f"{args.threshold * 100:g}%"
        ax.set_xlabel("Points per wavelength (PPW)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        ax.set_ylabel(f"Peak Memory ({memory_unit})")

        ax.grid(axis="x", which="major", linestyle="--", linewidth=0.5)
        ax.grid(axis="y", which="major", linestyle="--", linewidth=0.5)
        ax.grid(axis="y", which="minor", linestyle=":", linewidth=0.3)

        # In the legend, we want to have the CPU and GPU labels of the same solver on the same row. To achieve this, we can create a custom legend with two columns, where the first column contains the CPU solvers and the second column contains the GPU solvers. We can use the `ncol` parameter of `plt.legend()` to specify the number of columns in the legend.
        # The order of the solvers in the legend should be: 1st column: All CPU variants in the order of WaveSim, WaveSimPro, MacroMax, k-Wave (scalar), Meep; 2nd column: WaveSim, WaveSimPro, MacroMax, k-Wave (scalar), TDMS (vector).
        # Create a custom legend with two columns. Modify order of solvers in the legend.
        solvers_col1 = [
            "WaveSim CPU",
            "WaveSimPro CPU",
            "MacroMax CPU",
            "kWave CPU" if "scalar" in filename else None,
            "kWavePython CPU" if "scalar" in filename else None,
            "Meep CPU",
            "TDMS CPU" if "vector" in filename else None,
        ]
        solvers_col2 = [
            "WaveSim GPU",
            "WaveSimPro GPU",
            "MacroMax GPU",
            "kWave GPU" if "scalar" in filename else None,
            "kWavePython GPU" if "scalar" in filename else None,
        ]
        handles = []
        labels = []
        for solver in solvers_col1:
            if solver in ordered_solvers:
                (
                    display_name,
                    color,
                    marker,
                    linestyle,
                    markerfacecolor,
                ) = STYLES.get(solver, (solver, "#666666", "o", "-", "white"))

                handles.append(
                    plt.Line2D(
                        [0],
                        [0],
                        color=color,
                        marker=marker,
                        lw=0,
                        markerfacecolor="w" if "CPU" in solver else color,
                        markeredgewidth=0.75,
                        markersize=5,
                    )
                )
                labels.append(display_name)
        for solver in solvers_col2:
            if solver in ordered_solvers:
                (
                    display_name,
                    color,
                    marker,
                    linestyle,
                    markerfacecolor,
                ) = STYLES.get(solver, (solver, "#666666", "o", "-", "white"))

                handles.append(
                    plt.Line2D(
                        [0],
                        [0],
                        color=color,
                        marker=marker,
                        lw=0,
                        markerfacecolor="w" if "CPU" in solver else color,
                        markeredgewidth=0.75,
                        markersize=5,
                    )
                )
                labels.append(display_name)

        if "scalar" in filename:
            if len(ordered_solvers) <= 6:
                bbox_y = 1.15
            elif len(ordered_solvers) <= 8:
                bbox_y = 1.19
            else:
                bbox_y = 1.23
        elif "vector" in filename:
            if len(ordered_solvers) <= 6:
                bbox_y = 1.15
            elif len(ordered_solvers) <= 8:
                bbox_y = 1.15
            else:
                bbox_y = 1.19

        bbox_y += 0.12

        # handles, labels = ax.get_legend_handles_labels()
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="None",
                markersize=5,
                markerfacecolor="white",
                markeredgecolor="black",
                markeredgewidth=1.5,
                color="black",
            )
        )
        labels.append(f"Black outline: first PPW \nbelow {threshold_percent} relative error")

        legend = fig.legend(
            handles,
            labels,
            loc="outside upper center",
            ncol=2,
            columnspacing=1.0,
            bbox_to_anchor=(0.54, bbox_y),
            facecolor="none",
        )

        for text in legend.get_texts():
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
                    zorder=legend.get_zorder() + 1,
                )
            )
            text.set_alpha(0)

        # fig.suptitle(
        #     f"{example_title(filename)}\n(peak memory usage)",
        #     y=bbox_y + 0.1,
        # )

        fig.tight_layout()

        output = f"{filename}_memory_vs_ppw"
        for extension in ("png", "pdf"):
            fig.savefig(f"{output}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {output}.png and {output}.pdf")


if __name__ == "__main__":
    main()
