<a id="root-label"></a>

# A solver-agnostic benchmarking tool for grid-based wave-equation solvers

<!-- NOTE: README.MD IS AUTO-GENERATED FROM DOCS/SOURCE/README.RST. DO NOT EDIT README.MD DIRECTLY. -->

## What is this repository?

In this repository, we compare WaveSim [[1](#id45)], a tool to simulate the propagation of waves in complex, inhomogeneous structures, with some open source tools based on the modified Born series (MBS) [[2](#id31), [3](#id26)], finite-difference time-domain (FDTD) [[4](#id47), [5](#id36)] and pseudospectral time-domain (PSTD) method [[6](#id24)]. We also benchmark WaveSimPro [[7](#id44)], a commercial variant of WaveSim developed by [Rayfos Ltd.](https://www.rayfos.com/) in collaboration with the authors. The goal is to provide a comprehensive overview of the strengths and weaknesses of each method, as well as to identify areas for future research and development.

## Which tools are compared?

- WaveSim [[1](#id45), [3](#id26)] (MBS)
- WaveSimPro [[7](#id44)] (MBS)
- MacroMax [[8](#id40), [9](#id39), [10](#id27)] (MBS)
- Meep [[11](#id30)] (FDTD)
- k-Wave [[12](#id38)] (PSTD)
- k-Wave-python [[13](#id23)] (PSTD)
- TDMS [[14](#id37)] (PSTD)

## Installation

Meep only works with (64-bit) Linux, MacOS, or the [Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/#get-started), so ensure that you have the correct operating system to proceed with the installation.

First, clone the repository and navigate to the directory:

```shell
git clone https://github.com/IvoVellekoop/wavesim_benchmarks.git
cd wavesim_benchmarks
```

Python dependencies and optional integrations are declared in `pyproject.toml`. Meep is only available through the Conda workflow. Choose one of these three installation methods:

### Guided installer (recommended)

The guided installer sets up either a Conda environment with Meep or a Python virtual environment without Meep, then offers optional GPU, MATLAB Engine, or Octave support. Run it from the repository root:

```shell
python install.py
```

For a non-interactive installation, specify the choices directly:

```shell
python install.py --meep --gpu --engine matlab
python install.py --python-only --cpu-only --engine octave
```

### Conda environment with Meep

This method requires [Conda](https://www.anaconda.com/docs/getting-started/getting-started) (Miniconda is a lightweight option). The YAML creates the `wavesim_benchmarks` environment with Meep and the benchmark backends. Then activate it and add the desired optional extras from TOML:

```shell
conda env create -f environment.yml
conda activate wavesim_benchmarks
python -m pip install -e ".[gpu]"
```

GPU packages are optional; omit the `gpu` extra for a CPU-only setup. The extra installs matching CUDA 12 packages for CuPy and PyTorch. To upgrade an existing environment, use `python -m pip install --upgrade -e ".[gpu]"`. Choose at most one MATLAB/Octave integration:

```shell
python -m pip install -e ".[matlab]"
# or
python -m pip install -e ".[octave]"
```

Combine extras when needed, for example `python -m pip install -e ".[gpu,octave]"`. Install Octave separately before selecting the `octave` extra. The Octave extra currently uses Oct2Py 5.x to stay compatible with k-Wave’s SciPy requirement. MATLAB Engine requires a compatible MATLAB installation and is pinned for MATLAB R2025b; for another MATLAB release, update its version in `pyproject.toml` to the matching version listed in the [MATLAB Engine package history](https://pypi.org/project/matlabengine/#history).

### Python virtual environment without Meep

This option offers some more freedom in terms of the operating system, but means that Meep is not installed (and TDMS is recommended to be installed on a linux system). Create and activate a virtual environment, then install the benchmark extra. Add `gpu` and either `matlab` or `octave` as desired:

```shell
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[benchmark]"
# For example, include GPU and Octave support:
python -m pip install -e ".[benchmark,gpu,octave]"
```

For uv, use `uv sync --extra benchmark` and add optional extras with additional `--extra` flags, such as `uv sync --extra benchmark --extra gpu --extra octave`. For Poetry, use `poetry install --extras "benchmark gpu octave"`. Install Octave separately before adding its Python integration. GPU benchmark configurations are only used when a usable CUDA device is detected.

## Running the benchmarks

The benchmark scripts write logs, plots, and (for benchmarks with large simulations) field data under `logs/` relative to the current working directory. Run the selected scenario with the command-line tool:

```shell
wavesim-benchmarks scalar-1d
```

Available scenarios are `scalar-1d`, `scalar-2d`, `cylinder`, `vector-3d`, and `sphere`. The tool supports selecting solver backends and a smaller PPW sweep for quick checks:

```shell
wavesim-benchmarks scalar-1d --solver WaveSim --solver MacroMax --ppw 5 10
```

Use `--device CPU` or `--device GPU` to select the device; repeat `--device` to select both. For example, to run only GPU configurations:

```shell
wavesim-benchmarks scalar-1d --device GPU
```

GPU configurations require a usable CUDA device and are available only for solvers that support GPU execution. With no `--device` option, all available CPU and GPU configurations are run.

By default, the tool compares solver accuracy and simulation time. Add `--mode memory` to measure memory instead. CPU runs use currently available system RAM as their memory threshold; GPU runs use currently free VRAM. CPU-only memory runs do not initialize CUDA. Memory results are written to separate log files with a `_memory` suffix. The full point-per-wavelength sweep can take a long time, so use `--ppw` to run a smaller test first.

The cylinder and sphere accuracy benchmarks calculate a MatScat reference solution. They require the MatScat files included with the repository and a working MATLAB Engine or Octave integration. The free-space benchmarks use analytical reference solutions.

For Octave on Linux, one installation option is:

```shell
sudo apt-get install octave
```

Specific/additional installation instructions for each tool are provided below.

[WaveSim](#wavesim-py)

[WaveSimPro](#wavesimpro)

[MacroMax](#macromax)

[Meep](#meep)

[k-Wave](#kwave)

[k-Wave-python](#kwave-python)

[TDMS](#tdms)

<a id="wavesim-py"></a>

### WaveSim

WaveSim is installed using pip (already part of the conda environment creation using environment.yml). It is a Python package that provides a framework for simulating wave propagation in complex, inhomogeneous structures. WaveSim is based on the modified Born series (MBS) method and can be used to simulate acoustic, electromagnetic, and elastic waves.

<a id="wavesimpro"></a>

### WaveSimPro

WaveSimPro is an optional solver dependency. To install it in the currently active environment, select the `wavesimpro` extra:

```shell
python -m pip install -e ".[wavesimpro]"
```

The guided installer can install it with `python install.py --wavesimpro` or by selecting it when prompted. The extra pins WaveSimPro version 1.6.5, which is the version targeted by this project’s adapter.

<a id="macromax"></a>

### MacroMax

MacroMax is installed using pip (already part of the conda environment creation using environment.yml). We use the Python version of MacroMax with PyTorch for CPU and GPU acceleration. The GPU version of PyTorch requires a CUDA-enabled GPU and the appropriate drivers. The CPU version is available for all platforms.

<a id="meep"></a>

### Meep

Meep is installed using conda, available in the conda-forge channel. The Meep conda packages only work with Linux and MacOS, and only for 64-bit architectures. For Windows, they only work with the Windows Subsystem for Linux (WSL). Meep has serial and parallel versions. We use the latter, which requires MPI and the mpi4py package.

#### Parallel benchmark settings

The shared worker count is defined as `NUM_WORKERS` in `src/wavesim_benchmarks/parallel.py` (default: 4). It configures CPU threads for k-Wave and TDMS and MPI ranks for Meep. Change this single value to compare the solvers with the same requested CPU worker count. k-Wave GPU runs remain fixed at one thread.

Meep runs in a separate MPI worker subprocess, so the regular benchmark script can still run all selected solvers in one invocation. Set `MPIEXEC` to the desired `mpirun` or `mpiexec` executable if it is not the default on `PATH`. The selected launcher must match the MPI implementation used by the installed Meep package.

The MATLAB Engine is imported only when the MatScat analytical solution is requested, so starting a Meep worker does not initialize MATLAB.

Pass `single_process=True` to `MeepSolver` to initialize and run simulations in the current Python process instead of launching the persistent worker. This is useful when the MPI subprocess cannot start reliably; the solver still uses the installed Meep library. Memory monitoring also runs locally in this mode.

Only Meep’s MPI master rank writes the simulation result. The regular benchmark process writes benchmark logs and plots. By default, Meep memory benchmarking samples the MPI launcher and its rank processes, reporting one aggregate peak-memory value in GB (using proportional set size where available). With `single_process=True`, it samples the local Python process instead.

<a id="kwave"></a>

### k-Wave

Install the k-Wave toolbox in MATLAB (there are some posts in the k-Wave forum about installing it in Octave [here](https://www.k-wave.org/forum/forum/octave)), and if you would like to use the C++ simulation codes (CPU and GPU), [download the binaries](https://www.k-wave.org/download.php) (for Linux) and place them in the “binaries” directory within the k-Wave toolbox.

The option `NUM_WORKERS` in `src/wavesim_benchmarks/parallel.py` (default: 4) configures the number of CPU threads for k-Wave. The GPU version of k-Wave is always run with one thread.

<a id="kwave-python"></a>

### k-Wave-python

If it is not possible to install MATLAB and k-Wave does not work with Octave, you can use the k-Wave-python package, which is a Python implementation of the k-Wave toolbox. It is installed using pip (already part of the conda environment creation using environment.yml).

The option `NUM_WORKERS` in `src/wavesim_benchmarks/parallel.py` (default: 4) configures the number of CPU threads for k-Wave-python. The GPU version of k-Wave-python is always run with one thread.

<a id="tdms"></a>

### TDMS

TDMS needs to be compiled ([link](https://github-pages.ucl.ac.uk/TDMS/)), and needs FFTW and MATLAB. Once compiled, it can be used with MATLAB or Octave (the latter after modifications to the TDMS code).

The option `NUM_WORKERS` in `src/wavesim_benchmarks/parallel.py` (default: 4) configures the number of CPU threads for TDMS

When TDMS uses Octave, it prefers `octave-cli` if available. MATLAB library directories are excluded from `LD_LIBRARY_PATH` while Octave starts to avoid Qt and other library conflicts; Python’s environment is restored afterward. To choose a different Octave executable, set `OCTAVE_EXECUTABLE` before running Python. The TDMS `iteratefdtd_matrix.m` function must also use Octave’s `-mat7-binary` save format for `filesetup`; Octave does not implement MATLAB’s `-v7.3` option, and its `-hdf5` output is not readable by the TDMS binary.

## Acknowledgements

This work was supported by the ERC Proof of Concept grant WAVESIM (number 101069402), the Eurostars grant MOBOS (number 6630), and a Vici grant (number 21646) by the Dutch Research Council (NWO). This work was also supported in part by Rayfos Ltd., which provided complimentary commercial software licenses for WaveSimPro and access to their computational workstations for running the benchmarking simulations.

## Conflict of interest statement

Authors SM and IMV are the primary developers of WaveSim. Authors MK and VS are current employees and hold financial/equity interests in Rayfos Ltd., the developer of WaveSimPro. SM was previously an employee of Rayfos Ltd. WaveSimPro is proprietary commercial software developed by Rayfos Ltd. in collaboration with the authors SM and IMV that builds upon the open-source architecture of WaveSim. Rayfos Ltd. provided a complimentary software license, technical support, and access to their computational workstations for running the benchmarking simulations. To ensure the objectivity and reproducibility of the benchmarking results, all simulation scripts, with standardised inputs, have been made available in the public repository [[15](#id42)]. The authors declare no other competing financial or professional interests.

## References

<a name="id45"></a>[1]

Swapnil Mache and Ivo M. Vellekoop. WaveSim - A Python package for wave propagation simulation. URL: [https://github.com/IvoVellekoop/wavesim_py](https://github.com/IvoVellekoop/wavesim_py).

<a name="id31"></a>[2]

Gerwin Osnabrugge, Saroch Leedumrongwatthanakun, and Ivo M Vellekoop. A convergent Born series for solving the inhomogeneous Helmholtz equation in arbitrarily large media. *Journal of computational physics*, 322:113–124, 2016. [doi:10.1016/j.jcp.2016.06.034](https://doi.org/10.1016/j.jcp.2016.06.034).

<a name="id26"></a>[3]

Swapnil Mache and Ivo M. Vellekoop. Domain decomposition of the modified Born series approach for large-scale wave propagation simulations. *Journal of Computational Physics*, 550:114619, 2026.

<a name="id47"></a>[4]

Kane Yee. Numerical solution of initial boundary value problems involving Maxwell's equations in isotropic media. *IEEE Transactions on Antennas and Propagation*, 14(3):302–307, 1966. [doi:10.1109/TAP.1966.1138693](https://doi.org/10.1109/TAP.1966.1138693).

<a name="id36"></a>[5]

Allen Taflove and Susan C Hagnes. *Computational electrodynamics: The Finite-Difference Time-Domain Method*. Artech House, 1995.

<a name="id24"></a>[6]

Q. H. Liu. The PSTD algorithm: a time-domain method requiring only two cells per wavelength. *Microwave and Optical Technology Letters*, 15(3):158–165, 1997.

<a name="id44"></a>[7]

Rayfos Ltd. WaveSimPro. URL: [https://pypi.org/project/wavesimpro/](https://pypi.org/project/wavesimpro/).

<a name="id40"></a>[8]

T. Vettenburg, S. A. R. Horsley, and J. Bertolotti. Calculating coherent light-wave propagation in large heterogeneous media. *Opt. Express*, 27(9):11946–11967, Apr 2019. [doi:10.1364/OE.27.011946](https://doi.org/10.1364/OE.27.011946).

<a name="id39"></a>[9]

Laurynas Valantinas and Tom Vettenburg. Scaling up wave calculations with a scattering network. *Intelligent Computing*, 3:0098, 2024.

<a name="id27"></a>[10]

Tom Vettenburg. MacroMax [software]. 2019. [https://github.com/tttom/MacroMax](https://github.com/tttom/MacroMax).

<a name="id30"></a>[11]

Ardavan F. Oskooi, David Roundy, Mihai Ibanescu, Peter Bermel, J.D. Joannopoulos, and Steven G. Johnson. MEEP: a flexible free-software package for electromagnetic simulations by the FDTD method. *Computer Physics Communications*, 181(3):687–702, 2010. [doi:10.1016/j.cpc.2009.11.008](https://doi.org/10.1016/j.cpc.2009.11.008).

<a name="id38"></a>[12]

Bradley E. Treeby and Benjamin T. Cox. k-Wave: MATLAB toolbox for the simulation and reconstruction of photoacoustic wave fields. *Journal of Biomedical Optics*, 15(2):021314, 2010.

<a name="id23"></a>[13]

Farid Yagubbayli, David Sinden, and Walter Simson. k-Wave-Python. URL: [https://github.com/waltsims/k-wave-python](https://github.com/waltsims/k-wave-python).

<a name="id37"></a>[14]

Peter Munro and others. TDMS - The Time-Domain Maxwell Solver. [https://github.com/UCL/TDMS](https://github.com/UCL/TDMS).

<a name="id42"></a>[15]

Swapnil Mache and Ivo M. Vellekoop. WaveSim comparison. URL: [https://github.com/IvoVellekoop/wavesim_benchmarks](https://github.com/IvoVellekoop/wavesim_benchmarks).
