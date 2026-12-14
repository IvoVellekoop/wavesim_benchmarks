"""
Figures 3, 5, and 7: Plot the fastest benchmark time meeting a relative-error threshold
=======================================================================================
Generate Figs. 3, 5, and 7 in the paper, which show the fastest benchmark time meeting a relative-error threshold for different solvers. The data is extracted from the log files generated during the benchmarking process. Each solver is represented with distinct colors and markers, with CPU runs having unfilled markers and dotted lines, while GPU runs have filled markers and continuous lines. The plots also highlight extrapolated times for solvers that did not reach the threshold within the available data points.
The script takes one or more log filename bases (without .txt) as command-line arguments, and an optional relative-error threshold (default: 0.1, or 10%). It saves the plots in the same directory as the log files, with filenames indicating the figure number and benchmark times.

Example usage:
    python examples/fig_3_5_7_benchmark_times.py logs/vector_mie

To generate the figures for the paper:
    python examples/fig_3_5_7_benchmark_times.py logs/vector_mie.txt logs/scalar_cylinder.txt logs/scalar_freespace_2D_50_10.txt logs/scalar_freespace_2D_200_10.txt
"""

# sphinx_gallery_thumbnail_path = "_static/fig_3_scalar_cylinder_benchmark_times.png"

import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rc, rcParams
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

font = {"family": "sans-serif", "serif": ["Arial"], "size": 8}
rc("font", **font)
rcParams["mathtext.fontset"] = "cm"


def value_after(text, marker):
    """Extract the value following a field label, such as 'Time ' or 'RE '."""
    return text.split(marker, maxsplit=1)[-1].split(maxsplit=1)[0]


def solver_style(solver):
    """Return the display name, color, marker, and GPU status for a solver."""
    styles = {
        "Meep CPU": ("Meep (CPU)", "#EE6677", "o", False),
        "TDMS CPU": ("TDMS (CPU)", "#AA3377", "D", False),
        "kWave CPU": ("k-Wave (CPU)", "#AA3377", "D", False),
        "kWavePython CPU": ("k-Wave (CPU)", "#AA3377", "D", False),
        "MacroMax CPU": ("MacroMax (CPU)", "#66CCEE", "P", False),
        "WaveSim CPU": ("WaveSim (CPU)", "#4477AA", "X", False),
        "WaveSimPro CPU": ("WaveSimPro (CPU)", "#228833", "*", False),
        "kWave GPU": ("k-Wave (GPU)", "#AA3377", "D", True),
        "kWavePython GPU": ("k-Wave (GPU)", "#AA3377", "D", True),
        "MacroMax GPU": ("MacroMax (GPU)", "#66CCEE", "P", True),
        "WaveSim GPU": ("WaveSim (GPU)", "#4477AA", "X", True),
        "WaveSimPro GPU": ("WaveSimPro (GPU)", "#228833", "*", True),
    }
    return styles.get(solver, (solver, "#666666", "o", False))


def main():
    parser = argparse.ArgumentParser(description="Plot the fastest benchmark time meeting a relative-error threshold.")
    parser.add_argument(
        "filenames",
        nargs="*",
        default=["logs/vector_mie"],
        help="Log filename bases (without .txt); defaults to logs/vector_mie",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Relative-error threshold (default: 0.1, or 10%%)",
    )
    args = parser.parse_args()

    for filename in args.filenames:
        if not filename.endswith(".txt"):
            log_path = f"{filename}.txt"
        else:
            log_path = filename
            filename = filename.rsplit(".", maxsplit=1)[0]
        data = np.loadtxt(log_path, dtype=str, delimiter=";", ndmin=2)

        # Keep the fastest qualifying run for each solver/device combination, and also keep track of whether the time was extrapolated or not.
        qualifying_runs = {}
        kwave_python = False
        for row in data:
            raw_solver = row[0].split("Solver ", maxsplit=1)[-1].strip()
            time_s = float(value_after(row[4], "Time "))
            relative_error = float(value_after(row[7], "RE "))
            if "kWavePython" in raw_solver:
                kwave_python = True

            if relative_error <= args.threshold:
                if raw_solver not in qualifying_runs or time_s < qualifying_runs[raw_solver][0]:
                    qualifying_runs[raw_solver] = (
                        time_s,
                        False,
                    )  # Store the time and a flag indicating that it was not extrapolated.

        # if a solver/device combination did not reach the threshold, extrapolate its time to the threshold using all available data points. This is a simple linear extrapolation.
        for row in data:
            raw_solver = row[0].split("Solver ", maxsplit=1)[-1].strip()
            time_s = float(value_after(row[4], "Time "))
            relative_error = float(value_after(row[7], "RE "))

            if raw_solver not in qualifying_runs and relative_error > args.threshold:
                solver_rows = [r for r in data if r[0].split("Solver ", maxsplit=1)[-1].strip() == raw_solver]
                if len(solver_rows) < 2:
                    warnings.warn(f"Not enough data points to extrapolate for {raw_solver} in {log_path}.")
                    continue
                # Perform linear extrapolation to estimate the time and ppw at the threshold.
                times = np.array([float(value_after(r[4], "Time ")) for r in solver_rows])[-5:]
                errors = np.array([float(value_after(r[7], "RE ")) for r in solver_rows])[-5:]
                ppws = np.array([float(value_after(r[2], "ppw ")) for r in solver_rows])[-5:]

                # Fit a linear model to the log of the errors vs. ppw.
                coeffs_ppw = np.polyfit(ppws, np.log(errors), 1)
                # Calculate the ppw at which the error would reach the threshold.
                extrapolated_ppw = np.ceil((np.log(args.threshold) - coeffs_ppw[1]) / coeffs_ppw[0])

                # Fit a linear model to the log of the ppw vs. time.
                coeffs = np.polyfit(times, np.log(ppws), 1)
                # Calculate the time at which the error would reach the threshold.
                extrapolated_time = (np.log(extrapolated_ppw) - coeffs[1]) / coeffs[0]

                print(
                    f"Extrapolated time for {raw_solver} in {log_path}: {extrapolated_time:.5g} s at ppw {extrapolated_ppw:.3f}"
                )

                qualifying_runs[raw_solver] = (
                    extrapolated_time,
                    True,
                )  # Store the extrapolated time and a flag indicating that it was extrapolated.

                # for this solver, modify the style to indicate that it is extrapolated. For example, we can use a dashed edge for the bar.

        if not qualifying_runs:
            warnings.warn(f"No solver/device in {log_path} reached the threshold.")
            continue

        # Match the solver ordering used by plot_scalar.py and plot_vector.py.
        is_vector = "vector" in filename.lower() or any("TDMS" in solver for solver in qualifying_runs)
        order = (
            [
                "Meep CPU",
                "TDMS CPU",
                "MacroMax CPU",
                "WaveSim CPU",
                "WaveSimPro CPU",
                "MacroMax GPU",
                "WaveSim GPU",
                "WaveSimPro GPU",
            ]
            if is_vector
            else [
                "Meep CPU",
                "kWavePython CPU" if kwave_python else "kWave CPU",
                "MacroMax CPU",
                "WaveSim CPU",
                "WaveSimPro CPU",
                "kWavePython GPU" if kwave_python else "kWave GPU",
                "MacroMax GPU",
                "WaveSim GPU",
                "WaveSimPro GPU",
            ]
        )
        order_index = {solver: index for index, solver in enumerate(order)}
        runs = sorted(
            qualifying_runs.items(),
            key=lambda item: (order_index.get(item[0], len(order)), item[0]),
        )

        labels = [solver_style(solver)[0] for solver, _ in runs]

        # If solver is k-Wave, remove the time after steady-state
        num_periods_record = (
            12  # number of extra periods to record beyond steady state (to get the frequency domain solution)
        )
        ppw = np.array(
            [
                float(value_after(r[2], "ppw "))
                for r in data
                if r[0].split("Solver ", maxsplit=1)[-1].strip() in [solver for solver, _ in runs]
            ]
        )
        PPP = ppw / 0.3  # points per period (default cfl = 0.3)
        iterations_extra = num_periods_record * PPP
        iterations = np.array(
            [
                float(value_after(r[5], "Iterations "))
                for r in data
                if r[0].split("Solver ", maxsplit=1)[-1].strip() in [solver for solver, _ in runs]
            ]
        )
        total_iterations = iterations + iterations_extra
        # times is actually for total iterations. Compute for just iterations (without the extra iterations) by scaling the time by the ratio of iterations to total_iterations
        # if solver is TDMS, divide time by 4
        times = np.array(
            [
                (
                    np.round(time_s * (iterations[i] / total_iterations[i]), 2)
                    if "kWave" in solver
                    else time_s / 4 if "TDMS" in solver else time_s
                )
                for i, (solver, (time_s, _)) in enumerate(runs)
                if solver in [r[0].split("Solver ", maxsplit=1)[-1].strip() for r in data]
            ]
        )

        extrapolated_flags = [extrapolated for _, (_, extrapolated) in runs]
        colors = [solver_style(solver)[1] for solver, _ in runs]
        is_gpu = [solver_style(solver)[3] for solver, _ in runs]

        # Start bars at a positive baseline so they can be displayed on a log axis.
        baseline = times.min() * 0.8
        fig, ax = plt.subplots(figsize=(5, max(2, 0.4 * len(runs))))
        for i, extrapolated in enumerate(extrapolated_flags):
            bar = ax.barh(
                labels[i],
                times[i] - baseline,
                left=baseline,
                color="white" if not is_gpu[i] else colors[i],
                edgecolor=colors[i],
                linewidth=1,
                linestyle="--" if extrapolated else "-",
            )
            ax.bar_label(bar, labels=[f"{times[i]:.5g} s"], padding=3)
            if extrapolated:
                ax.text(
                    np.exp(np.log(times[i]) / 2),  # baseline * 1.05,
                    i,
                    "Extrapolated",
                    va="center",
                    ha="center",
                    color=colors[i],
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.5),
                )
        for tick in ax.get_yticklabels():
            label = tick.get_text()
            if "GPU" not in label:
                continue
            prefix, _, suffix = label.partition("GPU")
            regular_font = tick.get_fontproperties()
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
            ax.add_artist(
                AnnotationBbox(
                    rich_label,
                    tick.get_position(),
                    xycoords=tick.get_transform(),
                    box_alignment=(1, 0.5),
                    frameon=False,
                    pad=0,
                )
            )
            tick.set_visible(False)
        ax.set_xscale("log")
        ax.set_xlim(baseline, times.max() * 8 if times.max() > 1e3 else times.max() * 4)
        ax.invert_yaxis()
        ax.set_xlabel(f"Time (s)")

        cpu_gpu_legend = [
            Line2D([], [], color="#666666", marker="o", linestyle="None", markerfacecolor="white", label="CPU"),
            Line2D([], [], color="#666666", marker="o", linestyle="None", markerfacecolor="#666666", label="GPU"),
        ]
        ax.legend(handles=cpu_gpu_legend, loc="lower right", frameon=False)
        ax.grid(axis="x", which="major", linestyle="--", linewidth=0.5)
        ax.grid(axis="x", which="minor", linestyle=":", linewidth=0.3)
        fig.tight_layout()

        # Save the plot
        if "cylinder" in filename.lower():
            fignum = "3"
        elif "freespace" in filename.lower():
            if "50_10" in filename.lower():
                fignum = "5a"
            elif "200_10" in filename.lower():
                fignum = "5b"
        elif "mie" in filename.lower():
            fignum = "7"
        figname = (
            filename.rsplit("/", maxsplit=1)[0]
            + f"/fig_{fignum}_{filename.rsplit('/', maxsplit=1)[-1]}_benchmark_times"
        )
        for extension in ("png", "pdf"):
            fig.savefig(f"{figname}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {figname}.png and {figname}.pdf")


if __name__ == "__main__":
    main()
