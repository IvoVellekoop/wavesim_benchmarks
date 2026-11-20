"""
Plot the mean and 1 standard deviation of relative errors across film configurations. Also plot two other figures with the error in r and t coefficients.
"""

import numpy as np
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib import rc, rcParams

methods = [
    "meep_eps_averaging_True",
    "meep_eps_averaging_False",
    "staircase",
    "subpixel_average",
    # "bruggeman",
    # # "high_resolution",
]
labels = [
    "Subpixel smoothing",
    "No subpixel smoothing",
    "No subpixel smoothing",
    "Weighted Average",
    # "Bruggeman",
    # "High Resolution",
]
# colors = ["#332288", "#44AA99", "#CC6677", "#AA4499", "#882255", "#DDCC77"]
colors = ["#AA3377", "#EE6677", "#66CCEE", "#4477AA", "#228833"]
markers = ["v", "^", "+", "x", ".", "*"]
logs_dir = Path(__file__).resolve().parent.parent / "logs"
# logs_dir = Path(__file__).resolve().parent.parent / "logs/paper_scenario_3_final/logs"

files_by_configuration = defaultdict(dict)
for method in methods:
    # for path in logs_dir.glob(f"paper_*_{method}.txt"):
    for path in logs_dir.glob(f"ppt_*_{method}.txt"):
        configuration = path.name[: -len(f"_{method}.txt")]
        files_by_configuration[configuration][method] = path

if not files_by_configuration:
    raise FileNotFoundError(f"No simulation logs found in {logs_dir}")

for configuration, files in sorted(files_by_configuration.items()):
    missing_methods = set(methods) - files.keys()
    if missing_methods:
        raise FileNotFoundError(f"Missing logs for {configuration}: {', '.join(sorted(missing_methods))}")

font = {"family": "sans-serif", "serif": ["Arial"], "size": 8}
rc("font", **font)
rcParams["mathtext.fontset"] = "cm"

re_dict = {method: defaultdict(list) for method in methods}
r_err_dict = {method: defaultdict(list) for method in methods}
t_err_dict = {method: defaultdict(list) for method in methods}
for files in files_by_configuration.values():
    for method in methods:
        path = files[method]
        with path.open() as log_file:
            for line_number, line in enumerate(log_file, start=1):
                if not line.strip():
                    continue
                fields = {}
                for part in line.split(";"):
                    tokens = part.split(maxsplit=1)
                    if len(tokens) == 2:
                        fields[tokens[0]] = tokens[1]
                error_key = "RE" if method == "high_resolution" else "relative_error"
                try:
                    ppw = float(fields["ppw"])
                    r_error = float(fields["r_error"])
                    t_error = float(fields["t_error"])
                    relative_error = float(fields[error_key])
                except (KeyError, ValueError) as error:
                    raise ValueError(f"Could not parse {path}:{line_number}: {line.rstrip()}") from error
                re_dict[method][ppw].append(relative_error)
                r_err_dict[method][ppw].append(r_error)
                t_err_dict[method][ppw].append(t_error)

for idx, figure_name in enumerate(["re"]):  # , "r_error", "t_error"]):
    plt.figure(figsize=(5, 3))
    all_ppw_values = set()
    for i, method in enumerate(methods):
        if idx == 0:
            grouped_errors = re_dict[method]
        elif idx == 1:
            grouped_errors = r_err_dict[method]
        else:
            grouped_errors = t_err_dict[method]
        ppw_values = sorted(grouped_errors)
        means = [sum(grouped_errors[ppw]) / len(grouped_errors[ppw]) for ppw in ppw_values]
        # std_min = [
        #     mean - (sum((x - mean) ** 2 for x in grouped_errors[ppw]) / len(grouped_errors[ppw])) ** 0.5
        #     for mean, ppw in zip(means, ppw_values)
        # ]
        # std_max = [
        #     mean + (sum((x - mean) ** 2 for x in grouped_errors[ppw]) / len(grouped_errors[ppw])) ** 0.5
        #     for mean, ppw in zip(means, ppw_values)
        # ]
        all_ppw_values.update(ppw_values)

        plt.plot(
            ppw_values,
            means,
            label=labels[i],
            marker=markers[i],
            markersize=3,
            linewidth=0.5,
            color=colors[i],
        )
        # plt.fill_between(ppw_values, std_min, std_max, color=colors[i], alpha=0.2)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Points per wavelength")
    plt.ylabel("Relative Error")

    # Split into 2 legends: one for Meep and the other for WaveSim (also include the markers in the legend)
    # First two entries
    meep_legend = plt.legend(
        [plt.Line2D([0], [0], color=colors[i], marker=markers[i], markersize=3, linewidth=0.5) for i in range(2)],
        [labels[0], labels[1]],
        # loc="upper right",
        loc="best",
        title="Meep",
    )
    plt.gca().add_artist(meep_legend)
    # Remaining entries
    wave_sim_legend = plt.legend(
        [
            plt.Line2D([0], [0], color=colors[i], marker=markers[i], markersize=3, linewidth=0.5)
            for i in range(2, len(methods))
        ],
        [labels[i] for i in range(2, len(methods))],
        loc="lower left",
        # bbox_to_anchor=(1.0, 0.7),
        # loc="upper right",
        title="WaveSim",
    )
    plt.gca().add_artist(wave_sim_legend)

    plt.grid(axis="x", which="major", linestyle="--", linewidth=0.5)
    plt.grid(axis="x", which="minor", linestyle=":", linewidth=0.3)
    plt.grid(axis="y", which="major", linestyle="--", linewidth=0.5)
    unique_ppw_values = sorted(all_ppw_values)
    plt.xticks(unique_ppw_values, labels=[str(int(ppw)) for ppw in unique_ppw_values], rotation=90)
    # # yticks should be human readable and multiplied by 100 to represent percentage
    # yticks = plt.yticks()[0]
    # plt.yticks(yticks, labels=[f"{y:.0e}" if y < 1e-3 else f"{y:.0%}" for y in yticks])

    # plt.yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1], labels=["0.001%", "0.01%", "0.1%", "1%", "10%", "100%"])

    plt.yticks([1e-4, 1e-3, 1e-2, 1e-1, 1], labels=["0.01%", "0.1%", "1%", "10%", "100%"])
    plt.ylim([5e-5, 1.3])
    plt.xlim([3.8, 105])

    # if idx == 0:
    #     err = re_dict
    # elif idx == 1:
    #     err = r_err_dict
    # elif idx == 2:
    #     err = t_err_dict
    # ymin = min([min(err[method][ppw]) for method in methods for ppw in re_dict[method]])
    # ymax = max([max(err[method][ppw]) for method in methods for ppw in re_dict[method]])
    # print(f"Figure {figure_name}: ymin={ymin}, ymax={ymax}")
    # plt.ylim([6 * ymin, 1.8 * ymax])

    # if idx == 0:
    #     err = re_dict
    #     ymin = min([min(err[method][ppw]) for method in methods for ppw in re_dict[method]])
    #     ymax = max([max(err[method][ppw]) for method in methods for ppw in re_dict[method]])
    #     ymean = np.mean([np.mean(err[method][ppw]) for method in methods for ppw in re_dict[method]])
    #     print(f"Figure {figure_name}: ymin={ymin}, ymax={ymax}, ymean={ymean}")
    #     print(f"Variation around mean in percentage: {(ymax - ymin) / ymean * 100:.2f}%")
    #     print(f"Variation around mean in percentage: {(ymax - ymean) / ymean * 100:.2f}%")
    #     print(f"Variation around mean in percentage: {(ymean - ymin) / ymean * 100:.2f}%")
    #     # Variation in % of the mean per method per ppw:
    #     for method in methods:
    #         variation = []
    #         for ppw in re_dict[method]:
    #             ymean = np.mean(re_dict[method][ppw])
    #             ymin = min(re_dict[method][ppw])
    #             ymax = max(re_dict[method][ppw])
    #             variation.append((ymax - ymin) / ymean * 100)
    #             # print(
    #             #     f"Method {method}, ppw {ppw}: Variation around mean in percentage: {(ymax - ymin) / ymean * 100:.2f}%"
    #             # )
    #         print(f"Method {method}: Variation around mean in percentage: {np.mean(variation):.2f}%")

    plt.tight_layout()
    for extension in ("png", "pdf"):
        # plt.savefig(logs_dir / f"paper_relative_error_band_{figure_name}.{extension}", dpi=300, bbox_inches="tight")
        # plt.savefig(logs_dir / f"paper_relative_error_band_.{extension}", dpi=300, bbox_inches="tight")
        plt.savefig(logs_dir / f"ppt_relative_error_band_.{extension}", dpi=300, bbox_inches="tight")
    plt.close("all")
