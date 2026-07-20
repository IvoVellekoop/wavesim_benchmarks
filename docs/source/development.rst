.. _section-development:

Development
==============================================

Running the tests and examples
--------------------------------------------------
To download the source code, including tests and examples, clone the repository from GitHub :cite:`wavesim_compare`. `wavesim_compare` uses `conda` for package management, so you have to download and install conda first. Then, navigate to the location where you want to store the source code, and execute the following commands to clone the repository, set up the conda environment, and run the tests.

.. code-block:: shell

    git clone https://github.com/swapnilsmache/wavesim_compare
    cd wavesim_compare
    conda env create -f environment.yml
    conda activate wavesim_compare

The examples are located in the ``examples`` directory. 

Building the documentation
--------------------------------------------------

.. only:: html or markdown

    The html, and pdf versions of the documentation, as well as the `README.md` file in the root directory of the repository, are automatically generated from the docstrings in the source code and reStructuredText source files in the repository.

.. only:: latex

    The html version of the documentation, as well as the `README.md` file in the root directory of the repository, and the pdf document you are currently reading are automatically generated from the docstrings in the source code and reStructuredText source files in the repository.

After creating the conda environment with the `environment.yml` file as in the above section, you can use any PEP 621-compatible package manater to install all dependencies related to building the documentation. Below are the instructions for `uv`:

.. code-block:: shell

    uv pip install -r requirements.txt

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
