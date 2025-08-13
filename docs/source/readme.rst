.. _root_label:

Wavesim Comparison
=====================================

..
    NOTE: README.MD IS AUTO-GENERATED FROM DOCS/SOURCE/README.RST. DO NOT EDIT README.MD DIRECTLY.


What is this repository?
----------------------------------------------

In this repository, we compare wavesim_py :cite:`wavesim_py` with some open source tools based on the modified Born series (MBS) :cite:`osnabrugge2016convergent, mache2024domain`, finite-difference time-domain (FDTD) :cite:`yee1966numerical, taflove1995computational` and finite element method (FEM) :cite:`jin2015theory`. The goal is to provide a comprehensive overview of the strengths and weaknesses of each method, as well as to identify areas for future research and development.

Which tools are compared?
----------------------------------------------
- wavesim_py :cite:`wavesim_py` (MBS)
- MacroMax :cite:`valantinas2024scaling, macromax` (MBS)
- Meep :cite:`oskooi2010meep` (FDTD)
- FEniCS :cite:`logg2012automated, baratta2023dolfinx` (FEM)

Installation
----------------------------------------------

Meep only works with (64-bit) Linux, MacOS, or the `Windows Subsystem for Linux (WSL) <https://learn.microsoft.com/en-us/windows/wsl/#get-started>`_, so ensure that you have the correct operating system to proceed with the installation.

First, clone the repository and navigate to the directory::

    git clone https://github.com/swapnilsmache/wavesim_compare.git
    cd wavesim_compare

The installation of the tools is done in a conda environment (contained in `environment.yml <https://github.com/swapnilsmache/wavesim_compare/blob/main/environment.yml>`_) to avoid conflicts with other packages. Ensure that you have conda installed. If you don't have conda installed, you can install it by following the instructions for installing `Anaconda or Miniconda <https://www.anaconda.com/docs/getting-started/getting-started>`_.

To install the environment, run the following command:

    conda env create -f environment.yml

To activate the environment, run the following command:

    conda activate wavesim_comparison


Specific/additional installation instructions for each tool are provided below.

:ref:`macromax`

:ref:`meep`

:ref:`fenics`


.. _macromax:

1. MacroMax
^^^^^^^^^^^^^^^^^^

MacroMax is installed using pip. We use the python version of MacroMax with PyTorch for CPU and GPU acceleration. The GPU version of PyTorch requires a CUDA-enabled GPU and the appropriate drivers. The CPU version is available for all platforms.

.. _meep:

2. Meep
^^^^^^^^^^^^^^^^^^

Meep is installed using conda, available in the conda-forge channel. The Meep conda packages only work with Linux and MacOS, and only for 64-bit architectures. For Windows, they only work with the Windows Subsystem for Linux (WSL). Meep has serial and parallel versions. We use the latter, which requires MPI and the mpi4py package.

.. _fenics:

3. FEniCS
^^^^^^^^^^^^^^^^^^

FEniCS is installed using conda, available in the conda-forge channel. 

FEniCS uses PyVista for plotting, which might require the installation of some packages for the pyvista.start_xvfb() function:
    
    sudo apt install libgl1-mesa-glx xvfb

Some users may also encounter the error ``OSError: libXft.so.2: cannot open shared object file: No such file or directory``. This error can be solved by installing the libxft2 package:

    sudo apt-get install libxft2

%endmatter%
