#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Macromax 1D analytical solution example


import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.append('.')
import macromax
from macromax import log
from wavesim_compare.utilities import analytical_solution, relative_error
from wavesim_compare.utilities.plotting import plot_computed_and_reference

def analytical_1d():
    wavelength = 1e-6  # Wavelength in meters (1 um)

    # Set the sampling grid
    n_size = (512,)
    ppw = 4
    sample_pitch = wavelength / ppw
    source_position = n_size[0] // 2  # Source position in the grid

    # Compute the analytical solution
    c = wavelength * 1.e+6 / ppw * np.arange(n_size[0])
    c = c - c[source_position]
    e_analytical = analytical_solution(c, 1)

    # Macromax grid
    boundary_thickness = 4 * wavelength  # Boundary thickness in wavelengths
    boundary_width = int(boundary_thickness / sample_pitch)

    grid_shape = tuple([ns + 2 * boundary_width for ns in n_size])
    grid = macromax.Grid(shape=grid_shape, step=sample_pitch)

    # absorbing boundary
    bound = macromax.bound.LinearBound(grid, thickness=boundary_thickness, max_extinction_coefficient=0.25)

    # # define a point source at the center of the grid
    source = np.full(grid.shape, False)
    source[grid.shape[0] // 2] = True

    # define the medium
    permittivity = np.ones(grid.shape, dtype=np.complex64) ** 2

    callback=lambda s: s.residue > 1.e-6

    # The actual work is done here:
    start_time = time.perf_counter()
    # solution = macromax.solve(x_range, vacuum_wavelength=wavelength, source_distribution=source,
    solution = macromax.solve(grid, vacuum_wavelength=wavelength, source_distribution=source,
                              epsilon=permittivity, bound=bound, 
                              dtype=np.complex64,
                              callback=callback)
    log.info("Calculation time: %0.3fs." % (time.perf_counter() - start_time))
    print("Calculation time: %0.3fs." % (time.perf_counter() - start_time))
    print(f'solution.vectorial: {solution.vectorial}')  # Should be False for this example
    log.info('Displaying final result.')
    print(f'{solution.iteration} Iterations')
    print(solution.residue)

    # Crop the solution to the region of interest, excluding the boundaries
    # print(e_analytical.shape, solution.E.shape, solution.E[0, :].shape)
    roi = (slice(boundary_width, -boundary_width),)  # Region of interest excluding the boundaries
    e_solution = solution.E[0, *roi]
    # print(e_analytical.shape, e_solution.shape)
    assert e_analytical.shape == e_solution.shape, \
        f"Shape mismatch: e_analytical {e_analytical.shape}, e_solution {e_solution.shape}"

    e_solution = e_solution * 1e12

    # Calculate the relative error
    re = relative_error(e_solution, e_analytical)
    print(f"Relative error: {re:.2e}")

    # Plot the results
    plot_computed_and_reference(e_solution, e_analytical, pixel_size=wavelength * 1.e+6 / ppw, re=re)

    # plt.figure(dpi=120, figsize=(12, 7))

    # ax0 = plt.subplot(221)
    # plt.plot(c, e_analytical.real)
    # plt.title('Analytical solution')
    # ax0.set_xticklabels([])
    # plt.grid()

    # ax1 = plt.subplot(222)
    # plt.plot(c, e_analytical.imag)
    # plt.title('Analytical solution (imaginary part)')
    # ax1.set_xticklabels([])
    # ax1.set_yticklabels([])
    # plt.grid()

    # plt.subplot(223)
    # plt.plot(c, e_solution.real)
    # plt.title('Macromax solution')
    # plt.xlabel('x  [$\\mu$m]')
    # plt.grid()

    # ax3 = plt.subplot(224)
    # plt.plot(c, e_solution.imag)
    # plt.title('Macromax solution (imaginary part)')
    # ax3.set_yticklabels([])
    # plt.xlabel('x  [$\\mu$m]')
    # plt.legend()
    # plt.grid()

    # plt.suptitle(f'Relative error: {re:.2e}')
    # plt.tight_layout()
    # plt.show()

if __name__ == '__main__':
    start_time = time.perf_counter()
    analytical_1d()
    log.info(f'Total time: {time.perf_counter() - start_time:0.3f}s.')
