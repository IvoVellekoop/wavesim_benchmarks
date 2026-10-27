.. _section-development:

Development
==============================================

Running the tests and examples
--------------------------------------------------
To download the source code, including tests and examples, clone the repository
from GitHub :cite:`wavesim_compare`. Project dependencies are declared in
``pyproject.toml``. The README's installation section describes the three
supported setup methods: the guided installer, Conda with Meep, or a Python
virtual environment without Meep.

.. code-block:: shell

    git clone https://github.com/swapnilsmache/wavesim_compare
    cd wavesim_compare
    python install.py

Install the development extra in the chosen environment before running tests.
For Conda:

.. code-block:: shell

    conda activate wavesim_compare
    python -m pip install -e ".[dev]"
    python -m pytest

For the Python-only installation:

.. code-block:: shell

    source .venv/bin/activate
    python -m pip install -e ".[dev]"
    python -m pytest

The examples are located in the ``examples`` directory.

To run a benchmark, activate the environment and launch it from the repository
root. For example:

.. code-block:: shell

    wavesim-compare scalar-1d --ppw 5 10

The five scenarios are listed by ``wavesim-compare --list``. Benchmarks
default to accuracy and timing comparisons; pass ``--mode memory`` to measure
memory instead. See the installation section of the README for details about
optional solvers and reference-solution dependencies.
Optional backend availability checks run in isolated processes, so a native
crash while importing one backend does not terminate the listing command.

Building the documentation
--------------------------------------------------

.. only:: html or markdown

    The html, and pdf versions of the documentation, as well as the `README.md` file in the root directory of the repository, are automatically generated from the docstrings in the source code and reStructuredText source files in the repository.

.. only:: latex

    The html version of the documentation, as well as the `README.md` file in the root directory of the repository, and the pdf document you are currently reading are automatically generated from the docstrings in the source code and reStructuredText source files in the repository.

After creating the conda environment with the `environment.yml` file as in the above section, you can use any PEP 621-compatible package manater to install all dependencies related to building the documentation. Below are the instructions for `uv`:

.. code-block:: shell

    uv pip install -e .[benchmark,gpu,matlab,octave,wavesimpro,dev,docs]

Choose/omit the extras acccording to your needs and what is possible to install. The `docs` extra is required for building the documentation.

Note that for building the pdf version of the documentation, you need to have `xelatex` installed, which comes with the MiKTeX distribution of LaTeX :cite:`MiKTeX`. Then, run the following commands to build the html and pdf versions of the documentation, and to auto-generate `README.md`.

.. code-block:: shell

    cd docs
    make clean
    make html
    make markdown
    make latex
    cd _build/latex
    xelatex wavesim_compare
    xelatex wavesim_compare

Reporting bugs and contributing
--------------------------------------------------
Bugs can be reported through the GitHub issue tracking system. Better than reporting bugs, we encourage users to *contribute bug fixes, optimizations, and other improvements*. These contributions can be made in the form of a pull request :cite:`zandonellaMassiddaOpenScience2022`, which will be reviewed by the development team and integrated into the package when appropriate. Please contact the current development team through GitHub :cite:`wavesim_compare` or the `www.wavesim.org <https://www.wavesim.org/>`_ forum to coordinate such contributions.
