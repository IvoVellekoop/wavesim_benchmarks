"""
Plot the mean and min/max range of relative errors across film configurations.
"""

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import rc, rcParams

methods = [
    "meep_eps_averaging_True",
    "meep_eps_averaging_False",
    "staircase",
    "subpixel_average",
    "bruggeman",
    "high_resolution",
]
labels = [
    "Meep (subpixel smoothing)",
    "Meep (no subpixel smoothing)",
    "Staircase",
    "Subpixel Average",
    "Bruggeman",
    "High Resolution",
]
colors = ["#332288", "#44AA99", "#CC6677", "#AA4499", "#882255", "#DDCC77"]
markers = ["v", "^", "+", "x", ".", "*"]
logs_dir = Path(__file__).resolve().parent.parent / "logs"

files_by_configuration = defaultdict(dict)
for method in methods:
    for path in logs_dir.glob(f"paper_*_{method}.txt"):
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

errors_by_method_and_ppw = {method: defaultdict(list) for method in methods}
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
                    relative_error = float(fields[error_key])
                except (KeyError, ValueError) as error:
                    raise ValueError(f"Could not parse {path}:{line_number}: {line.rstrip()}") from error
                errors_by_method_and_ppw[method][ppw].append(relative_error)

plt.figure(figsize=(5, 3))
all_ppw_values = set()
for i, method in enumerate(methods):
    grouped_errors = errors_by_method_and_ppw[method]
    ppw_values = sorted(grouped_errors)
    means = [sum(grouped_errors[ppw]) / len(grouped_errors[ppw]) for ppw in ppw_values]
    # minimums = [min(grouped_errors[ppw]) for ppw in ppw_values]
    # maximums = [max(grouped_errors[ppw]) for ppw in ppw_values]
    # instead of the maximum and minium, try plotting the standard deviation as a shaded region around the mean
    minimums = [
        mean - (sum((x - mean) ** 2 for x in grouped_errors[ppw]) / len(grouped_errors[ppw])) ** 0.5
        for mean, ppw in zip(means, ppw_values)
    ]
    maximums = [
        mean + (sum((x - mean) ** 2 for x in grouped_errors[ppw]) / len(grouped_errors[ppw])) ** 0.5
        for mean, ppw in zip(means, ppw_values)
    ]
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
    plt.fill_between(ppw_values, minimums, maximums, color=colors[i], alpha=0.2)

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Points per wavelength")
plt.ylabel("Relative Error")
plt.legend()
plt.grid(axis="x", which="major", linestyle="--", linewidth=0.5)
plt.grid(axis="x", which="minor", linestyle=":", linewidth=0.3)
plt.grid(axis="y", which="major", linestyle="--", linewidth=0.5)
unique_ppw_values = sorted(all_ppw_values)
plt.xticks(unique_ppw_values, labels=[str(int(ppw)) for ppw in unique_ppw_values], rotation=90)
plt.tight_layout()
for extension in ("png", "pdf"):
    plt.savefig(logs_dir / f"paper_relative_error_band.{extension}", dpi=300, bbox_inches="tight")
plt.close("all")
