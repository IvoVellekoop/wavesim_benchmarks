"""
Plot permittivity
=================
Plot a figure/image of the permittivity structure for visualization. It should show the individual voxels, and the color should represent the permittivity value. There should be 4 subplots in 1 column, 4 rows, for the 4 methods: high resolution, staircase, subpixel average, and bruggeman. The x-axis should represent the spatial position in wavelengths, and the y-axis should represent pixel size. Add a text box to indicate the permittivity values of the background and the thin film, and the effective medium where applicable. The figure should have a title indicating the method used for preprocessing. The figure should be saved as a PNG and PDF file.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc, rcParams

from preprocessing import preprocess_permittivity
from sim_params import (
    FILENAME,
    SIM_SIZE,
    WAVELENGTH,
    PIXEL_SIZE,
    N_BG,
    N_FILM,
    FILM_START,
    FILM_END,
)

font = {"family": "sans-serif", "serif": ["Arial"], "size": 8}
rc("font", **font)
rcParams["mathtext.fontset"] = "cm"

methods = ["staircase", "subpixel_average", "bruggeman", "high_resolution"]
labels = ["Staircase", "Average", "Bruggeman", "High Resolution"]

_, ax = plt.subplots(figsize=(5, 2.5), nrows=4, ncols=1)
for i, method in enumerate(methods):
    # Preprocess the permittivity
    permittivity_to_use, pixel_size_to_use = preprocess_permittivity(
        method, SIM_SIZE, PIXEL_SIZE, WAVELENGTH, N_BG, N_FILM, FILM_START, FILM_END
    )
    ppw_to_use = int(WAVELENGTH / pixel_size_to_use)  # update ppw for the high resolution simulation
    x = np.arange(0, SIM_SIZE, pixel_size_to_use)  # update grid points in wavelengths

    # Plot the permittivity structures
    plt.subplot(4, 1, i + 1)
    # xlim should be approximately from film_start to film_end, but with some padding to the nearest integer wavelength + 1 on both sides
    x_low = int(np.floor(FILM_START)) - 0.5
    x_high = int(np.ceil(FILM_END)) + 0.5

    # compute aspect such the the height of the image is always the same irrespective of the sim_size and pixel_size_to_use so that the 4 subplots have the same height
    aspect = ((x_high - x_low) / pixel_size_to_use) / 20
    plt.imshow(
        permittivity_to_use.reshape(-1, 1).T,
        cmap="Wistia",
        extent=(0, SIM_SIZE, 0, pixel_size_to_use),
        aspect=aspect,
    )
    plt.title(labels[i])
    plt.xlim(x_low, x_high)

    if i == 3:
        plt.xlabel("Spatial Position (wavelengths)")
    else:
        # Add minor ticks for every pixel_size wavelengths, but don't label them
        plt.xticks(
            np.arange(x_low, x_high, pixel_size_to_use),
            labels=["" for _ in np.arange(x_low, x_high, pixel_size_to_use)],
        )
    plt.grid(axis="x", which="major", linestyle="--", linewidth=0.5)
    plt.grid(axis="x", which="minor", linestyle=":", linewidth=0.3)

    # permittivity_to_use contains (at least 2) different permittivity values in (at least 3) regions, and thus with (at least 4) different boundaries. So the number of regions is always number of unique values in permittivity_to_use + 1, and the number of boundaries is always the number of unique values in permittivity_to_use + 2.
    # So we use these three pieces of information to show the permittivity value in the center of each region.
    # We can use np.unique to get the unique values and their indices. Then we can use plt.text to add the text box with the permittivity value in the center of each region. Keep in mind that we are plotting only from x_low to x_high, not the entire permittivity_to_use array, so we need to adjust the indices accordingly.

    # Get the part of the permittivity_to_use array that is within the x_low and x_high range
    permittivity_to_use = permittivity_to_use[(x >= x_low) & (x <= x_high)]
    x = x[(x >= x_low) & (x <= x_high)]

    unique_values, indices = np.unique(permittivity_to_use, return_index=True)
    # the above step gives 1 less unique value and 2 fewer indices than the actual. So first correct that.

    unique_values1, indices1 = np.unique(permittivity_to_use[max(indices) :], return_index=True)

    unique_values = np.concatenate((unique_values, unique_values1[np.where(indices1 > 0)[0]]))
    indices = np.concatenate((indices, max(indices) + indices1[np.where(indices1 > 0)]))

    # also add the last index to get the boundary of the last region. The last region has the same permittivity value as the first region.
    indices = np.append(indices, len(permittivity_to_use))

    # Sort uniq_values and indices based on the order of indices, so that we can use them to plot the text boxes in the correct order.
    unique_values = np.take_along_axis(unique_values, np.argsort(indices[:-1]), axis=0)
    indices = np.sort(indices)

    # replace last inddices element with -1
    indices[-1] = -1

    for j, value in enumerate(unique_values):
        # compute the center of the region in x coordinates
        x_center = (x[indices[j]] + x[indices[j + 1]]) / 2
        plt.text(
            x_center,
            pixel_size_to_use / 2,
            f"{value:.2f}",
            fontsize=6,
            ha="center",
            va="center",
        )

# Have just one ylabel pixel_size for all subplots
plt.figtext(0.02, 0.5, "Pixel Size", rotation=90, va="center", ha="center")

# # Have just one common colorbar for all subplots, with the label "Permittivity"
# cbar_ax = plt.gcf().add_axes((0.99, 0.15, 0.02, 0.7))
# cbar = plt.colorbar(ax[0].images[0], cax=cbar_ax)
# cbar.set_label("Permittivity")

plt.suptitle(f"Thin film from {FILM_START} to {FILM_END} wavelengths")
for extension in ("png", "pdf"):
    plt.savefig(f"{FILENAME}_schematic.{extension}", dpi=300, bbox_inches="tight", pad_inches=0.1)
plt.close("all")
