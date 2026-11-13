"""
Global simulation parameters for the subpixel simulation and plotting scripts
=============================================================================
This script defines the common simulation parameters used in the subpixel simulation and plotting scripts. It includes the size of the simulation domain, wavelength of light, refractive indices of the background medium and thin film, and the start and end positions of the thin film. The script also computes the wavenumbers in the background medium and thin film. Each simulation configuration has a unique name, which is used to save the logs and plots. The parameters are defined as constants to ensure consistency across different scripts and allow for easy modification in one place.

This script should also be able to take command line arguments to override the default parameters. The command line arguments should be in the form of --parameter_name value, where parameter_name is the name of the parameter to override and value is the new value for that parameter. The script should parse the command line arguments and update the corresponding parameters accordingly. This allows for easy experimentation with different simulation configurations without modifying the code directly.
"""

import os
import time
import argparse
import numpy as np

# Create argument parser
parser = argparse.ArgumentParser(description="Simulation parameters")
parser.add_argument(
    "--filename",
    type=str,
    help="Unique name for the simulation configuration",
    default=os.environ.get("FILENAME", f"{time.strftime('%Y%m%d_%H%M')}"),
)
parser.add_argument(
    "--sim_size",
    type=int,
    help="Size of the simulation domain in wavelengths",
    default=int(os.environ.get("SIM_SIZE", "10")),
)
parser.add_argument("--wavelength", type=float, help="Wavelength of light in vacuum", default=1.0)
parser.add_argument("--n_bg", type=float, help="Refractive index of the background medium", default=1.0)
parser.add_argument("--n_film", type=float, help="Refractive index of the thin film", default=1.5)
parser.add_argument(
    "--film_start",
    type=float,
    help="Start position of the thin film",
    default=float(os.environ.get("FILM_START", "4.6")),
)
parser.add_argument(
    "--film_end", type=float, help="End position of the thin film", default=float(os.environ.get("FILM_END", "5.3"))
)

# Parse command line arguments
args = parser.parse_args()

# Update parameters based on command line arguments
if args.filename is not None:
    FILENAME = f"logs/{args.filename}"
if args.sim_size is not None:
    SIM_SIZE = args.sim_size
if args.wavelength is not None:
    WAVELENGTH = args.wavelength
if args.n_bg is not None:
    N_BG = args.n_bg
if args.n_film is not None:
    N_FILM = args.n_film
if args.film_start is not None:
    FILM_START = args.film_start
if args.film_end is not None:
    FILM_END = args.film_end

# define common simulation parameters for different scripts

# Define parameters for a simulation configuration

# # First results
# FILENAME = "logs/20261109"  # unique name for the simulation configuration
# SIM_SIZE = 100  # size of the simulation domain in wavelengths
# WAVELENGTH = 0.5  # wavelength of light in vacuum
# N_BG = 1.0  # refractive index of the background medium
# N_FILM = 1.5  # refractive index of the thin film
# FILM_START = 40.312
# FILM_END = 45.587

# Trial with band by shifting the film start and end positions within a voxel
# FILENAME = f"logs/{time.strftime("%Y%m%d_%H%M")}"  # unique name for the simulation configuration based on the current date and time
# FILENAME = "logs/paper"
# SIM_SIZE = 10  # size of the simulation domain in wavelengths
# WAVELENGTH = 1.0  # wavelength of light in vacuum
# N_BG = 1.0  # refractive index of the background medium
# N_FILM = 1.5  # refractive index of the thin film
# FILM_START = 4.6
# FILM_END = 5.3

# Compute parameters common to all simulation configurations
FILM_THICKNESS = FILM_END - FILM_START  # thickness of the thin film

PPW = 4
assert PPW >= 2 * np.max(
    np.abs([N_BG, N_FILM])
), "ppw must be at least 2 times the maximum refractive index to satisfy the Nyquist criterion"
PIXEL_SIZE = WAVELENGTH / PPW  # pixel size in wavelengths

k_bg = 2 * np.pi * N_BG / WAVELENGTH  # wavenumber in the background medium
k_film = 2 * np.pi * N_FILM / WAVELENGTH  # wavenumber in the thin film


# print(
#     f"Simulation parameters: FILENAME: {FILENAME}\nSIM_SIZE: {SIM_SIZE}\t\tWAVELENGTH: {WAVELENGTH}\t\tPPW: {PPW}\t\tPIXEL_SIZE: {PIXEL_SIZE:.4f}\nN_BG: {N_BG}\t\tN_FILM: {N_FILM}\nFILM_START: {FILM_START}\tFILM_END: {FILM_END}"
# )
