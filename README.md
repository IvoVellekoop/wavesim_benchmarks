<a id="root-label"></a>

# Wavesim Comparison

<!-- NOTE: README.MD IS AUTO-GENERATED FROM DOCS/SOURCE/README.RST. DO NOT EDIT README.MD DIRECTLY. -->

## What is this repository?

In this repository, we compare wavesim_py [[1](#id32)] with some open source tools based on the modified Born series (MBS) [[2](#id22), [3](#id17)], finite-difference time-domain (FDTD) [[4](#id34), [5](#id26)] and finite element method (FEM) [[6](#id14)]. The goal is to provide a comprehensive overview of the strengths and weaknesses of each method, as well as to identify areas for future research and development.

## Which tools are compared?

- wavesim_py [[1](#id32)] (MBS)
- MacroMax [[7](#id27), [8](#id18)] (MBS)
- Meep [[9](#id21)] (FDTD)
- FEniCS [[10](#id16), [11](#id13)] (FEM)

## Installation

First, clone the repository and navigate to the directory:

```default
git clone https://github.com/swapnilsmache/wavesim_compare.git
cd wavesim_compare
```

The installation of the tools is done in a conda environment (contained in [environment.yml](https://github.com/swapnilsmache/wavesim_compare/blob/main/environment.yml)) to avoid conflicts with other packages. Ensure that you have conda installed. If you don’t have conda installed, you can install it by following the instructions for installing [Anaconda or Miniconda](https://www.anaconda.com/docs/getting-started/getting-started).

To install the environment, run the following command:

> conda env create -f environment.yml

To activate the environment, run the following command:

> conda activate wavesim_comparison

Specific/additional installation instructions for each tool are provided below.

[1. MacroMax](#macromax)

[2. Meep](#meep)

[3. FEniCS](#fenics)

<a id="macromax"></a>

### 1. MacroMax

MacroMax is installed using pip. We use the python version of MacroMax with PyTorch for CPU and GPU acceleration. The GPU version of PyTorch requires a CUDA-enabled GPU and the appropriate drivers. The CPU version is available for all platforms.

<a id="meep"></a>

### 2. Meep

Meep is installed using conda, available in the conda-forge channel. The Meep conda packages only work with Linux and MacOS, and only for 64-bit architectures. For Windows, they only work with the Windows Subsystem for Linux (WSL). Meep has serial and parallel versions. We use the latter, which requires MPI and the mpi4py package.

<a id="fenics"></a>

### 3. FEniCS

FEniCS is installed using conda, available in the conda-forge channel.

FEniCS uses PyVista for plotting, which requires the installation of some packages for the pyvista.start_xvfb() function:

> sudo apt install libgl1-mesa-glx xvfb

## Acknowledgements

This work was supported by…

## Conflict of interest statement

The authors declare no conflict of interest.

## References
