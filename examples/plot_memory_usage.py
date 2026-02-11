import numpy as np
import matplotlib.pyplot as plt

filename = "logs/log_compare_memory_usage"
figname = filename
filenames = [
    f"{filename}_Meep_CPU",
    f"{filename}_MacroMax_CPU",
    f"{filename}_MacroMax_GPU",
    f"{filename}_WaveSim_CPU",
    f"{filename}_WaveSim_GPU",
]

num_solvers = len(filenames)
pixel_size_list = [None] * num_solvers
solver_list = [None] * num_solvers
voxels_list = [None] * num_solvers
memory_usage_list = [None] * num_solvers
for idx, filename in enumerate(filenames):
    data = np.loadtxt(f"{filename}.txt", dtype=str, delimiter=";")

    pixel_size = [data[i, 2] for i in range(len(data))]
    pixel_size = np.array([float(pixel_size[i].split("pixel size ", maxsplit=1)[-1]) for i in range(len(pixel_size))])
    pixel_size_list[idx] = pixel_size

    solver = [data[i, 0] for i in range(len(data))]
    solver = np.array([solver[i].split("Solver ", maxsplit=1)[-1] for i in range(len(solver))])
    solver_list[idx] = solver

    bw = 4  # if "Meep" in filename else 10

    voxels = [data[i, 1] for i in range(len(data))]
    voxels = [voxels[i].split("sim size ", maxsplit=1)[-1] for i in range(len(voxels))]
    voxels = np.array(
        [
            np.prod(  # product over all dimensions
                [
                    int(
                        (
                            int(voxels[j][1:-1].split(", ")[i])  # get sim size in micrometer (μm)in each dimension
                            + bw * 2  # add boundary widths to each dimension
                        )
                        / pixel_size[j]
                    )  # divide by pixel size to get number of voxels
                    for i in range(len(voxels[j][1:-1].split(", ")))  # loop over each dimensions
                ]
            )
            for j in range(len(voxels))
        ]
    )
    voxels_list[idx] = voxels

    memory_usage = [data[i, 5] for i in range(len(data))]
    memory_usage = [memory_usage[i].split("peak memory ", maxsplit=1)[-1] for i in range(len(memory_usage))]
    memory_usage = np.array([float(memory_usage[i].split(" GB", maxsplit=1)[0]) for i in range(len(memory_usage))])
    memory_usage_list[idx] = memory_usage

    if idx == 0:
        max_memory = data[0, 6]
        max_memory = max_memory.split("max memory ", maxsplit=1)[-1]
        max_memory = float(max_memory.split(" GB", maxsplit=1)[0])

params = dict({"example": "memory", "figsize": (4, 4), "nrows": 1, "ncols": 1})
fig, axs = plt.subplots(figsize=params["figsize"], nrows=params["nrows"], ncols=params["ncols"], sharex=True)

# list of colours, linetypes, markers, marker facecolors for each solver
c_meep = "#CCBB44"
c_wavesim = "#228833"
c_macromax = "#4477AA"
c = [c_meep, c_macromax, c_macromax, c_wavesim, c_wavesim]
linestyle = [":", ":", "-", ":", "-"]
# marker = ["*", "X", "x", "o", "."]
marker = ["*", "X", "X", "o", "o"]
facecolors = ["none", "none", c_macromax, "none", c_wavesim]  # keep CPU runs unfilled
for i in range(num_solvers):
    axs.plot(
        voxels_list[i],
        memory_usage_list[i],
        c=c[i],
        ls=linestyle[i],
        lw=0.5,
        marker=marker[i],
        markersize=4,
        markeredgewidth=0.5,
        mec=c[i],
        mfc=facecolors[i],
        label=solver_list[i][0],
    )
    # axs.scatter(
    #     voxels_list[i],
    #     memory_usage_list[i],
    #     s=20,
    #     lw=0.75,
    #     marker=marker[i],
    #     facecolors=facecolors[i],
    #     edgecolors=c[i],
    #     label=solver_list[i][0],
    # )
axs.axhline(max_memory, color="#EE6677", linestyle="--")
axs.set_xscale("log")
axs.set_xlabel("Voxels")
axs.set_ylabel("Peak Memory (GB)")
axs.legend(loc="upper left", bbox_to_anchor=(0.0, 0.97))
axs.grid(True, which="major", linestyle="--", linewidth=0.5)
axs.grid(True, which="minor", linestyle=":", linewidth=0.3)
# axs.get_xaxis().get_major_formatter().set_useOffset(False)
# axs.get_xaxis().get_major_formatter().set_powerlimits((0, 5))
# axs.get_xaxis().get_major_formatter().set_useMathText(True)
# # axs.get_xaxis().get_major_formatter().set_scientific(True)

plt.savefig(f"{figname}.png", bbox_inches="tight", pad_inches=0.03, dpi=300)
plt.savefig(f"{figname}.pdf", bbox_inches="tight", pad_inches=0.03, dpi=300)
plt.close("all")
