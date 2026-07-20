<a id="root-label"></a>

# WaveSim Comparison

<!-- NOTE: README.MD IS AUTO-GENERATED FROM DOCS/SOURCE/README.RST. DO NOT EDIT README.MD DIRECTLY. -->

## What is this repository?

In this repository, we compare WaveSim [[1](#id34)], a tool to simulate the propagation of waves in complex, inhomogeneous structures, with some open source tools based on the modified Born series (MBS) [[2](#id23), [3](#id18)], finite-difference time-domain (FDTD) [[4](#id36), [5](#id27)] and pseudospectral time-domain method [[6](#id16)]. The goal is to provide a comprehensive overview of the strengths and weaknesses of each method, as well as to identify areas for future research and development.

## Which tools are compared?

- WaveSim [[1](#id34), [3](#id18)] (MBS)
- MacroMax [[7](#id30), [8](#id29), [9](#id19)] (MBS)
- Meep [[10](#id22)] (FDTD)
- k-Wave [[11](#id28)] (PSTD)

## Installation

Meep only works with (64-bit) Linux, MacOS, or the [Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/#get-started), so ensure that you have the correct operating system to proceed with the installation.

First, clone the repository and navigate to the directory:

```default
git clone https://github.com/swapnilsmache/wavesim_compare.git
cd wavesim_compare
```

The installation of the tools is done in a conda environment (contained in [environment.yml](https://github.com/swapnilsmache/wavesim_compare/blob/main/environment.yml)) to avoid conflicts with other packages. Ensure that you have conda installed. If you don’t have conda installed, you can install it by following the instructions for installing [Anaconda or Miniconda](https://www.anaconda.com/docs/getting-started/getting-started) (We recommend Miniconda for a lightweight installation).

To install the environment, run the following command:

> conda env create -f environment.yml

To activate the environment, run the following command:

> conda activate compare_wavesim

To be able to compare with tools that rely on MATLAB (for example, k-Wave), make sure you have MATLAB installed on your Linux/WSL system. Install the appropriate [matlabengine](https://pypi.org/project/matlabengine/) version for your Python and MATLAB version from [here](https://pypi.org/project/matlabengine/#history). For example, if you have Python version >=3.9 but <3.13 and MATLAB version R2025b:

> pip install matlabengine==25.2.2

If it is not possible to install MATLAB and the matlabengine (the latter can only be installed when it finds a MATLAB installation), you can also use [Octave](https://wiki.octave.org/Category:Installation) and it’s Python bridge: [oct2py](https://pypi.org/project/oct2py/). For example, for Octave:

> sudo apt-get install octave

And then to install oct2py, run the following command:

> pip install oct2py

Specific/additional installation instructions for each tool are provided below.

[1. MacroMax](#macromax)

[2. Meep](#meep)

[3. k-Wave](#kwave)

<a id="macromax"></a>

### 1. MacroMax

MacroMax is installed using pip (already part of the conda environment creation using environment.yml). We use the Python version of MacroMax with PyTorch for CPU and GPU acceleration. The GPU version of PyTorch requires a CUDA-enabled GPU and the appropriate drivers. The CPU version is available for all platforms.

<a id="meep"></a>

### 2. Meep

Meep is installed using conda, available in the conda-forge channel. The Meep conda packages only work with Linux and MacOS, and only for 64-bit architectures. For Windows, they only work with the Windows Subsystem for Linux (WSL). Meep has serial and parallel versions. We use the latter, which requires MPI and the mpi4py package.

<a id="kwave"></a>

### 3. k-Wave

Install the k-Wave toolbox in MATLAB (there are some posts in the k-Wave forum about installing it in Octave [here](https://www.k-wave.org/forum/forum/octave)), and if you would like to use the C++ simulation codes (CPU and GPU), [download the binaries](https://www.k-wave.org/download.php) (for Linux) and place them in the “binaries” directory within the k-Wave toolbox.

## Acknowledgements

This work was supported by…

## Conflict of interest statement

The authors declare no conflict of interest.

## References
