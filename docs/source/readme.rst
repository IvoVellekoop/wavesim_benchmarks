.. _root_label:

========================================================================
A solver-agnostic benchmarking tool for grid-based wave-equation solvers
========================================================================

..
    NOTE: README.MD IS AUTO-GENERATED FROM DOCS/SOURCE/README.RST. DO NOT EDIT README.MD DIRECTLY.


What is this repository?
----------------------------------------------

In this repository, we compare WaveSim :cite:`wavesim_py`, a tool to simulate the propagation of waves in complex, inhomogeneous structures, with some open source tools based on the modified Born series (MBS) :cite:`osnabrugge2016convergent, mache2026domain`, finite-difference time-domain (FDTD) :cite:`yee1966numerical, taflove1995computational` and pseudospectral time-domain (PSTD) method :cite:`liu1997pstd`. We also benchmark WaveSimPro :cite:`wavesimpro`, a commercial variant of WaveSim developed by `Rayfos Ltd. <https://www.rayfos.com/>`_ in collaboration with the authors. The goal is to provide a comprehensive overview of the strengths and weaknesses of each method, as well as to identify areas for future research and development.

Which tools are compared?
----------------------------------------------
- WaveSim :cite:`mache2026domain, wavesim_py` (MBS)
- WaveSimPro :cite:`wavesimpro` (MBS)
- MacroMax :cite:`vettenburg2019calculating, valantinas2024scaling, macromax` (MBS)
- Meep :cite:`oskooi2010meep` (FDTD)
- k-Wave :cite:`treeby2010kwave` (PSTD)
- k-Wave-python :cite:`k-Wave-Python` (PSTD)
- TDMS :cite:`tdms` (PSTD)

Installation
----------------------------------------------

Meep only works with (64-bit) Linux, MacOS, or the `Windows Subsystem for Linux (WSL) <https://learn.microsoft.com/en-us/windows/wsl/#get-started>`_, so ensure that you have the correct operating system to proceed with the installation.

First, clone the repository and navigate to the directory:

.. code-block:: shell

    git clone https://github.com/IvoVellekoop/wavesim_benchmarks.git
    cd wavesim_benchmarks

Python dependencies and optional integrations are declared in ``pyproject.toml``. Meep is only available through the Conda workflow. Choose one of these three installation methods:

Guided installer (recommended)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The guided installer sets up either a Conda environment with Meep or a Python virtual environment without Meep, then offers optional GPU, MATLAB Engine, or Octave support. Run it from the repository root:

.. code-block:: shell

    python install.py

For a non-interactive installation, specify the choices directly:

.. code-block:: shell

    python install.py --meep --gpu --engine matlab
    python install.py --python-only --cpu-only --engine octave

Conda environment with Meep
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This method requires `Conda <https://www.anaconda.com/docs/getting-started/getting-started>`_ (Miniconda is a lightweight option). The YAML creates the ``wavesim_benchmarks`` environment with Meep and the benchmark backends. Then activate it and add the desired optional extras from TOML:

.. code-block:: shell

    conda env create -f environment.yml
    conda activate wavesim_benchmarks
    python -m pip install -e ".[gpu]"

GPU packages are optional; omit the ``gpu`` extra for a CPU-only setup. The extra installs matching CUDA 12 packages for CuPy and PyTorch. To upgrade an existing environment, use ``python -m pip install --upgrade -e ".[gpu]"``. Choose at most one MATLAB/Octave integration:

.. code-block:: shell

    python -m pip install -e ".[matlab]"
    # or
    python -m pip install -e ".[octave]"

Combine extras when needed, for example ``python -m pip install -e ".[gpu,octave]"``. Install Octave separately before selecting the ``octave`` extra. The Octave extra currently uses Oct2Py 5.x to stay compatible with k-Wave's SciPy requirement. MATLAB Engine requires a compatible MATLAB installation and is pinned for MATLAB R2025b; for another MATLAB release, update its version in ``pyproject.toml`` to the matching version listed in the `MATLAB Engine package history <https://pypi.org/project/matlabengine/#history>`_.

Python virtual environment without Meep
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This option offers some more freedom in terms of the operating system, but means that Meep is not installed (and TDMS is recommended to be installed on a linux system). Create and activate a virtual environment, then install the benchmark extra. Add ``gpu`` and either ``matlab`` or ``octave`` as desired:

.. code-block:: shell

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -e ".[benchmark]"
    # For example, include GPU and Octave support:
    python -m pip install -e ".[benchmark,gpu,octave]"

For uv, use ``uv sync --extra benchmark`` and add optional extras with additional ``--extra`` flags, such as ``uv sync --extra benchmark --extra gpu --extra octave``. For Poetry, use ``poetry install --extras "benchmark gpu octave"``. Install Octave separately before adding its Python integration. GPU benchmark configurations are only used when a usable CUDA device is detected.

Running the benchmarks
----------------------------------------------

The benchmark scripts write logs, plots, and (for benchmarks with large simulations) field data under ``logs/`` relative to the current working directory. Run the selected scenario with the command-line tool:

.. code-block:: shell

    wavesim-benchmarks scalar-1d

Available scenarios are ``scalar-1d``, ``scalar-2d``, ``cylinder``, ``vector-3d``, and ``sphere``. The tool supports selecting solver backends and a smaller PPW sweep for quick checks:

.. code-block:: shell

    wavesim-benchmarks scalar-1d --solver WaveSim --solver MacroMax --ppw 5 10

Use ``--device CPU`` or ``--device GPU`` to select the device; repeat ``--device`` to select both. For example, to run only GPU configurations:

.. code-block:: shell

    wavesim-benchmarks scalar-1d --device GPU

GPU configurations require a usable CUDA device and are available only for solvers that support GPU execution. With no ``--device`` option, all available CPU and GPU configurations are run.


By default, the tool compares solver accuracy and simulation time. Add ``--mode memory`` to measure memory instead. CPU runs use currently available system RAM as their memory threshold; GPU runs use currently free VRAM. CPU-only memory runs do not initialize CUDA. Memory results are written to separate log files with a ``_memory`` suffix. The full point-per-wavelength sweep can take a long time, so use ``--ppw`` to run a smaller test first.

The cylinder and sphere accuracy benchmarks calculate a MatScat reference solution. They require the MatScat files included with the repository and a working MATLAB Engine or Octave integration. The free-space benchmarks use analytical reference solutions.

For Octave on Linux, one installation option is:

.. code-block:: shell

    sudo apt-get install octave

Specific/additional installation instructions for each tool are provided below.

:ref:`wavesim_py`

:ref:`wavesimpro`

:ref:`macromax`

:ref:`meep`

:ref:`kwave`

:ref:`kwave-python`

:ref:`tdms`

.. _wavesim_py:

WaveSim
^^^^^^^^^^^^^^^^^^

WaveSim is installed using pip (already part of the conda environment creation using environment.yml). It is a Python package that provides a framework for simulating wave propagation in complex, inhomogeneous structures. WaveSim is based on the modified Born series (MBS) method and can be used to simulate acoustic, electromagnetic, and elastic waves.

.. _wavesimpro:

WaveSimPro
^^^^^^^^^^^^^^^^^^

WaveSimPro is an optional solver dependency. To install it in the currently active environment, select the ``wavesimpro`` extra:

.. code-block:: shell

    python -m pip install -e ".[wavesimpro]"

The guided installer can install it with ``python install.py --wavesimpro`` or by selecting it when prompted. The extra pins WaveSimPro version 1.6.5, which is the version targeted by this project's adapter.

.. _macromax:

MacroMax
^^^^^^^^^^^^^^^^^^

MacroMax is installed using pip (already part of the conda environment creation using environment.yml). We use the Python version of MacroMax with PyTorch for CPU and GPU acceleration. The GPU version of PyTorch requires a CUDA-enabled GPU and the appropriate drivers. The CPU version is available for all platforms.

.. _meep:

Meep
^^^^^^^^^^^^^^^^^^

Meep is installed using conda, available in the conda-forge channel. The Meep conda packages only work with Linux and MacOS, and only for 64-bit architectures. For Windows, they only work with the Windows Subsystem for Linux (WSL). Meep has serial and parallel versions. We use the latter, which requires MPI and the mpi4py package.

Parallel benchmark settings
"""""""""""""""""""""""""""

The shared worker count is defined as ``NUM_WORKERS`` in ``src/wavesim_benchmarks/parallel.py`` (default: 4). It configures CPU threads for k-Wave and TDMS and MPI ranks for Meep. Change this single value to compare the solvers with the same requested CPU worker count. k-Wave GPU runs remain fixed at one thread.

Meep runs in a separate MPI worker subprocess, so the regular benchmark script can still run all selected solvers in one invocation. Set ``MPIEXEC`` to the desired ``mpirun`` or ``mpiexec`` executable if it is not the default on ``PATH``. The selected launcher must match the MPI implementation used by the installed Meep package.

The MATLAB Engine is imported only when the MatScat analytical solution is requested, so starting a Meep worker does not initialize MATLAB.

Pass ``single_process=True`` to ``MeepSolver`` to initialize and run simulations in the current Python process instead of launching the persistent worker. This is useful when the MPI subprocess cannot start reliably; the solver still uses the installed Meep library. Memory monitoring also runs locally in this mode.

Only Meep's MPI master rank writes the simulation result. The regular benchmark process writes benchmark logs and plots. By default, Meep memory benchmarking samples the MPI launcher and its rank processes, reporting one aggregate peak-memory value in GB (using proportional set size where available). With ``single_process=True``, it samples the local Python process instead.

.. _kwave:

k-Wave
^^^^^^^^^^^^^^^^^^

Install the k-Wave toolbox in MATLAB (there are some posts in the k-Wave forum about installing it in Octave `here <https://www.k-wave.org/forum/forum/octave>`_), and if you would like to use the C++ simulation codes (CPU and GPU), `download the binaries <https://www.k-wave.org/download.php>`_ (for Linux) and place them in the "binaries" directory within the k-Wave toolbox.

The option ``NUM_WORKERS`` in ``src/wavesim_benchmarks/parallel.py`` (default: 4) configures the number of CPU threads for k-Wave. The GPU version of k-Wave is always run with one thread.

.. _kwave-python:

k-Wave-python
^^^^^^^^^^^^^^^^^^

If it is not possible to install MATLAB and k-Wave does not work with Octave, you can use the k-Wave-python package, which is a Python implementation of the k-Wave toolbox. It is installed using pip (already part of the conda environment creation using environment.yml).

The option ``NUM_WORKERS`` in ``src/wavesim_benchmarks/parallel.py`` (default: 4) configures the number of CPU threads for k-Wave-python. The GPU version of k-Wave-python is always run with one thread.

.. _tdms:

TDMS
^^^^^^^^^^^^^^^^^^

TDMS needs to be compiled (`link <https://github-pages.ucl.ac.uk/TDMS/>`_), and needs FFTW and MATLAB. Once compiled, it can be used with MATLAB or Octave (the latter after modifications to the TDMS code).

The option ``NUM_WORKERS`` in ``src/wavesim_benchmarks/parallel.py`` (default: 4) configures the number of CPU threads for TDMS

When TDMS uses Octave, it prefers ``octave-cli`` if available. MATLAB library directories are excluded from ``LD_LIBRARY_PATH`` while Octave starts to avoid Qt and other library conflicts; Python's environment is restored afterward. To choose a different Octave executable, set ``OCTAVE_EXECUTABLE`` before running Python. The TDMS ``iteratefdtd_matrix.m`` function must also use Octave's ``-mat7-binary`` save format for ``filesetup``; Octave does not implement MATLAB's ``-v7.3`` option, and its ``-hdf5`` output is not readable by the TDMS binary.

%endmatter%
