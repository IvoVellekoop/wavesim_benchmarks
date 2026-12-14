"""
Figure 9: Benchmark memory usage
================================
Generate Fig. 9 in the paper, which shows the peak memory usage (in GiB) needed to meet a relative-error threshold for different solvers (similar to Figs. 3, 5, and 7 for time). The data is extracted from the log files generated during the benchmarking process. Each solver is represented with distinct colors, with CPU runs having unfilled bars and GPU runs having filled bars. Extrapolated values are indicated with dashed outlines and labeled as "Extrapolated".

To generate the figure for the paper:
    python examples/fig_9_benchmark_memory.py logs/vector_mie.txt
"""

# sphinx_gallery_thumbnail_path = "_static/fig_9_vector_mie_benchmark_memory.png"

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rc, rcParams
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

from fig_8_memory_vs_ppw import (
    MEMORY_LOG_SUFFIXES,
    SOLVER_ORDER,
    STYLES,
    read_main_log,
    read_memory_log,
)

rc("font", family="sans-serif", serif=["Arial"], size=8)
rcParams["mathtext.fontset"] = "cm"


def benchmark_memory(main_path, threshold):
    """Find the least peak memory of matching runs meeting the error threshold."""
    filename = main_path.with_suffix("")
    results = {}
    for solver, accuracy_runs in read_main_log(main_path).items():
        suffix = MEMORY_LOG_SUFFIXES.get(solver)
        if suffix is None:
            warnings.warn(f"No memory-log mapping for solver {solver!r}; skipping it.")
            continue

        memory_path = Path(f"{filename}_memory_{suffix}.txt")
        if not memory_path.exists():
            warnings.warn(f"Memory log not found: {memory_path}; skipping {solver}.")
            continue

        memory_runs = read_memory_log(memory_path)
        points = []
        for pixel_size, error in accuracy_runs:
            match = next(
                (memory for size, memory in memory_runs if np.isclose(size, pixel_size, rtol=1e-9, atol=0)),
                None,
            )
            if match is None:
                warnings.warn(f"No memory record for {solver} at pixel size {pixel_size:g} in {memory_path}.")
                continue
            if (
                not all(np.isfinite(value) for value in (pixel_size, error, match))
                or pixel_size <= 0
                or error < 0
                or match <= 0
            ):
                warnings.warn(f"Invalid pixel size, error, or peak memory for {solver} at pixel size {pixel_size:g}.")
                continue
            points.append((round(1 / pixel_size), error, match))

        qualifying = [memory for _, error, memory in points if error <= threshold]
        if qualifying:
            results[solver] = (min(qualifying), False)
        elif any(error <= threshold for _, error in accuracy_runs):
            warnings.warn(f"No matching memory record for a qualifying {solver} run in {main_path}.")
        elif len(points) >= 2:
            # Use the same extrapolation as the memory-vs-PPW figure.
            ppws, errors, memories = np.array(sorted(points)[-5:]).T
            if len(np.unique(ppws)) < 2 or len(np.unique(memories)) < 2:
                warnings.warn(f"Not enough distinct points to extrapolate memory for {solver} in {main_path}.")
                continue
            error_slope, error_intercept = np.polyfit(ppws, np.log(errors), 1)
            memory_slope, memory_intercept = np.polyfit(memories, np.log(ppws), 1)
            if error_slope >= 0 or memory_slope <= 0:
                warnings.warn(f"Cannot extrapolate a decreasing error and increasing memory for {solver}.")
                continue
            estimated_ppw = np.ceil((np.log(threshold) - error_intercept) / error_slope)
            if not np.isfinite(estimated_ppw) or estimated_ppw <= ppws.max():
                warnings.warn(f"Invalid extrapolated PPW for {solver} in {main_path}.")
                continue
            estimated_memory = (np.log(estimated_ppw) - memory_intercept) / memory_slope
            if not np.isfinite(estimated_memory) or estimated_memory <= 0:
                warnings.warn(f"Invalid extrapolated memory for {solver} in {main_path}.")
                continue
            results[solver] = (estimated_memory, True)
            print(f"Extrapolated memory for {solver}: {estimated_memory:.5g} GiB at PPW {estimated_ppw:g}")
        else:
            warnings.warn(f"Not enough matching data points to extrapolate memory for {solver} in {main_path}.")
    return results


def plot_benchmark_memory(main_path, threshold):
    results = benchmark_memory(main_path, threshold)
    if not results:
        warnings.warn(f"No benchmark memory results for {main_path}.")
        return

    order_index = {solver: index for index, solver in enumerate(SOLVER_ORDER)}
    runs = sorted(results.items(), key=lambda item: (order_index.get(item[0], len(order_index)), item[0]))
    memories = np.array([memory for _, (memory, _) in runs])
    baseline = memories.min() * 0.8
    fig, ax = plt.subplots(figsize=(5, max(2, 0.4 * len(runs))))
    for i, (solver, (memory, extrapolated)) in enumerate(runs):
        label, color, _, _, is_gpu = STYLES.get(solver, (solver, "#666666", "o", "-", False))
        bar = ax.barh(
            label,
            memory - baseline,
            left=baseline,
            color=color if is_gpu else "white",
            edgecolor=color,
            linewidth=1,
            linestyle="--" if extrapolated else "-",
        )
        ax.bar_label(bar, labels=[f"{memory:.3g} GiB"], padding=3)
        if extrapolated:
            ax.text(
                np.sqrt(baseline * memory),
                i,
                "Extrapolated",
                va="center",
                ha="center",
                color=color,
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
    ax.set_xlim(baseline, memories.max() * 3)
    ax.invert_yaxis()
    ax.set_xlabel("Peak memory (GiB)")
    ax.legend(
        handles=[
            Line2D([], [], color="#666666", marker="o", linestyle="None", markerfacecolor="white", label="CPU"),
            Line2D([], [], color="#666666", marker="o", linestyle="None", markerfacecolor="#666666", label="GPU"),
        ],
        loc="lower right",
        frameon=False,
    )
    ax.grid(axis="x", which="major", linestyle="--", linewidth=0.5)
    ax.grid(axis="x", which="minor", linestyle=":", linewidth=0.3)
    fig.tight_layout()
    figname = main_path.parts[0] + f"/fig_9_{main_path.parts[1].split('.txt')[0]}_benchmark_memory"
    for extension in ("png", "pdf"):
        fig.savefig(f"{figname}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {figname}.png and {figname}.pdf")


def main():
    parser = argparse.ArgumentParser(description="Plot peak memory needed to meet a relative-error threshold.")
    parser.add_argument(
        "filenames",
        nargs="*",
        default=["logs/vector_mie"],
        help="Main log filename bases (without .txt); defaults to logs/vector_mie",
    )
    parser.add_argument("--threshold", type=float, default=0.1, help="Relative-error threshold (default: 0.1)")
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("--threshold must be a positive finite number")
    for filename in args.filenames:
        main_path = Path(filename)
        if main_path.suffix != ".txt":
            main_path = Path(f"{filename}.txt")
        plot_benchmark_memory(main_path, args.threshold)


if __name__ == "__main__":
    main()
