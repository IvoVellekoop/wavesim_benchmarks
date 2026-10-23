.. _root_label:

WaveSim Comparison
=====================================

..
    NOTE: README.MD IS AUTO-GENERATED FROM DOCS/SOURCE/README.RST. DO NOT EDIT README.MD DIRECTLY.


What is this repository?
----------------------------------------------

In this repository, we compare WaveSim :cite:`wavesim_py`, a tool to simulate the propagation of waves in complex, inhomogeneous structures, with some open source tools based on the modified Born series (MBS) :cite:`osnabrugge2016convergent, mache2026domain`, finite-difference time-domain (FDTD) :cite:`yee1966numerical, taflove1995computational` and pseudospectral time-domain method :cite:`liu1997pstd`. The goal is to provide a comprehensive overview of the strengths and weaknesses of each method, as well as to identify areas for future research and development.

Which tools are compared?
----------------------------------------------
- WaveSim :cite:`mache2026domain, wavesim_py` (MBS)
- MacroMax :cite:`vettenburg2019calculating, valantinas2024scaling, macromax` (MBS)
- Meep :cite:`oskooi2010meep` (FDTD)
- k-Wave :cite:`treeby2010kwave` (PSTD)

Installation
----------------------------------------------

Meep only works with (64-bit) Linux, MacOS, or the `Windows Subsystem for Linux (WSL) <https://learn.microsoft.com/en-us/windows/wsl/#get-started>`_, so ensure that you have the correct operating system to proceed with the installation.

First, clone the repository and navigate to the directory::

    git clone https://github.com/swapnilsmache/wavesim_compare.git
    cd wavesim_compare

The installation of the tools is done in a conda environment (contained in `environment.yml <https://github.com/swapnilsmache/wavesim_compare/blob/main/environment.yml>`_) to avoid conflicts with other packages. Ensure that you have conda installed. If you don't have conda installed, you can install it by following the instructions for installing `Anaconda or Miniconda <https://www.anaconda.com/docs/getting-started/getting-started>`_ (We recommend Miniconda for a lightweight installation).

To install the environment, run the following command:

    conda env create -f environment.yml

To activate the environment, run the following command:

    conda activate compare_wavesim

To be able to compare with tools that rely on MATLAB (for example, k-Wave), make sure you have MATLAB installed on your Linux/WSL system. Install the appropriate `matlabengine <https://pypi.org/project/matlabengine/>`_ version for your Python and MATLAB version from `here <https://pypi.org/project/matlabengine/#history>`_. For example, if you have Python version >=3.9 but <3.13 and MATLAB version R2025b:

    pip install matlabengine==25.2.2

If it is not possible to install MATLAB and the matlabengine (the latter can only be installed when it finds a MATLAB installation), you can also use `Octave <https://wiki.octave.org/Category:Installation>`_ and it's Python bridge: `oct2py <https://pypi.org/project/oct2py/>`_. For example, for Octave:

    sudo apt-get install octave

And then to install oct2py, run the following command:

    pip install oct2py

When TDMS uses Octave, it prefers ``octave-cli`` if available. MATLAB library directories are excluded from ``LD_LIBRARY_PATH`` while Octave starts to avoid Qt and other library conflicts; Python's environment is restored afterward. To choose a different Octave executable, set ``OCTAVE_EXECUTABLE`` before running Python. The TDMS ``iteratefdtd_matrix.m`` function must also use Octave's ``-mat7-binary`` save format for ``filesetup``; Octave does not implement MATLAB's ``-v7.3`` option, and its ``-hdf5`` output is not readable by the TDMS binary.

Specific/additional installation instructions for each tool are provided below.

:ref:`macromax`

:ref:`meep`

:ref:`kwave`


.. _macromax:

1. MacroMax
^^^^^^^^^^^^^^^^^^

MacroMax is installed using pip (already part of the conda environment creation using environment.yml). We use the Python version of MacroMax with PyTorch for CPU and GPU acceleration. The GPU version of PyTorch requires a CUDA-enabled GPU and the appropriate drivers. The CPU version is available for all platforms.

.. _meep:

2. Meep
^^^^^^^^^^^^^^^^^^

Meep is installed using conda, available in the conda-forge channel. The Meep conda packages only work with Linux and MacOS, and only for 64-bit architectures. For Windows, they only work with the Windows Subsystem for Linux (WSL). Meep has serial and parallel versions. We use the latter, which requires MPI and the mpi4py package.

Parallel benchmark settings
----------------------------------------------

The shared worker count is defined as ``NUM_WORKERS`` in ``src/wavesim_compare/parallel.py`` (default: 1). It configures CPU threads for k-Wave and TDMS and MPI ranks for Meep. Change this single value to compare the solvers with the same requested CPU worker count. k-Wave GPU runs remain fixed at one thread.

Meep runs in a separate MPI worker subprocess, so the regular benchmark script can still run all selected solvers in one invocation. Set ``MPIEXEC`` to the desired ``mpirun`` or ``mpiexec`` executable if it is not the default on ``PATH``. The selected launcher must match the MPI implementation used by the installed Meep package.

Only Meep's MPI master rank writes the simulation result. The regular benchmark process writes benchmark logs and plots. Meep memory benchmarking samples the MPI launcher and its rank processes, reporting one aggregate peak-memory value in GB (using proportional set size where available).

.. _kwave:

3. k-Wave
^^^^^^^^^^^^^^^^^^

Install the k-Wave toolbox in MATLAB (there are some posts in the k-Wave forum about installing it in Octave `here <https://www.k-wave.org/forum/forum/octave>`_), and if you would like to use the C++ simulation codes (CPU and GPU), `download the binaries <https://www.k-wave.org/download.php>`_ (for Linux) and place them in the "binaries" directory within the k-Wave toolbox.

%endmatter%
