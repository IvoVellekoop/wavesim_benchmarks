"""
Plotting code
=============
Load 6 logs (meep with and without subpixel smoothing, high resolution, staircase, subpixel average, bruggeman) and plot the relative error as a function of ppw
"""

import matplotlib.pyplot as plt
from matplotlib import rc, rcParams
from sim_params import FILENAME

font = {"family": "sans-serif", "serif": ["Arial"], "size": 8}
rc("font", **font)
rcParams["mathtext.fontset"] = "cm"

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

logs = []
for method in methods:
    with open(f"{FILENAME}_{method}.txt", "r") as f:
        logs.append(f.readlines())

# Plot the relative error as a function of ppw
plt.figure(figsize=(5, 3))
for i, (method, log) in enumerate(zip(methods, logs)):
    ppw_values = []
    re_values = []
    for line in log:
        parts = line.split(";")
        ppw = float(parts[1].split()[-1])
        re = float(parts[2].split()[-1])
        ppw_values.append(ppw)
        re_values.append(re)
    plt.loglog(
        ppw_values,
        re_values,
        label=labels[i],
        marker=markers[i],
        markersize=3,
        linewidth=0.5,
        color=colors[i],
    )

plt.xlabel("Points per wavelength")
plt.ylabel("Relative Error")
plt.legend(framealpha=0.5)
plt.grid(axis="x", which="major", linestyle="--", linewidth=0.5)
plt.grid(axis="x", which="minor", linestyle=":", linewidth=0.3)
plt.grid(axis="y", which="major", linestyle="--", linewidth=0.5)
# even though the xscale is log, the x ticks should be linear, so set the x ticks to be the unique ppw values in the logs
unique_ppw_values = sorted(set(ppw for log in logs for line in log for ppw in [float(line.split(";")[1].split()[-1])]))
plt.xticks(unique_ppw_values, labels=[str(int(ppw)) for ppw in unique_ppw_values])
plt.tight_layout()
for extension in ("png", "pdf"):
    plt.savefig(f"{FILENAME}_relative_error.{extension}", dpi=300, bbox_inches="tight")
plt.close("all")
