import numpy as np
import matplotlib.pyplot as plt

filename = "logs/log_compare_memory_usage.txt"

params = dict({"example": "memory", "figsize": (4, 4), "nrows": 1, "ncols": 1})

data = np.loadtxt(filename, dtype=str, delimiter=";")
wavelength = 1.0

pixel_size = [data[i, 2] for i in range(len(data))]
pixel_size = np.array([float(pixel_size[i].split("pixel size ", maxsplit=1)[-1]) for i in range(len(pixel_size))])
len_ = len(np.unique(pixel_size))
pixel_size = pixel_size.reshape(len_, -1)
num_solvers = pixel_size.shape[1]
ppw = np.round(wavelength / pixel_size).astype(int)

solver = [data[i, 0] for i in range(len(data))]
solver = np.array([solver[i].split("Solver ", maxsplit=1)[-1] for i in range(len(solver))])
solver = solver.reshape(len_, -1)

sim_size = [data[i, 1] for i in range(len(data))]
sim_size = [sim_size[i].split("sim size ", maxsplit=1)[-1] for i in range(len(sim_size))]
sim_size = np.array(
    [
        np.prod(
            [int(sim_size[j][1:-1].split(", ")[i]) for i in range(len(sim_size[j][1:-1].split(", ")))]
        )  # product to get cubic wavelengths
        for j in range(len(sim_size))
    ]
)
sim_size = sim_size.reshape(len_, -1)

order = np.zeros_like(sim_size)
for idx, val in enumerate(solver):
    order[idx, 0] = np.argwhere(val == "WaveSim CPU")[0][0]
    order[idx, 1] = np.argwhere(val == "MacroMax CPU")[0][0]
    order[idx, 2] = np.argwhere(val == "Meep CPU")[0][0]
    order[idx, 3] = np.argwhere(val == "WaveSim GPU")[0][0]
    order[idx, 4] = np.argwhere(val == "MacroMax GPU")[0][0]

solver = np.take_along_axis(solver, order.astype(int), axis=1)
pixel_size = np.take_along_axis(pixel_size, order.astype(int), axis=1)
sim_size = np.take_along_axis(sim_size, order.astype(int), axis=1)

fig, axs = plt.subplots(figsize=params["figsize"], nrows=params["nrows"], ncols=params["ncols"], sharex=True)

# list of colours, linetypes, markers
clm = ["g-o", "b-*", "r-x", "g:o", "b:*"]

for i in range(num_solvers):
    axs.plot(ppw[:, i], sim_size[:, i], clm[i], lw=1.0, markersize=5, label=solver[0, i])
axs.set_xlabel("Points per wavelength")
axs.set_ylabel("Simulation size (cubic wavelengths)")
axs.set_xticks([*ppw[:, 0]])
axs.legend()
axs.grid(True, which="major", linestyle="--", linewidth=0.5)
axs.grid(True, which="minor", linestyle=":", linewidth=0.3, axis="y")
axs.get_yaxis().get_major_formatter().set_useOffset(False)
axs.get_yaxis().get_major_formatter().set_powerlimits((0, 5))
axs.get_yaxis().get_major_formatter().set_useMathText(True)
# axs.get_yaxis().get_major_formatter().set_scientific(True)

figname = filename.split(".txt", maxsplit=1)[0]
plt.savefig(f"{figname}.png", bbox_inches="tight", pad_inches=0.03, dpi=300)
plt.savefig(f"{figname}.pdf", bbox_inches="tight", pad_inches=0.03, dpi=300)
plt.close("all")
