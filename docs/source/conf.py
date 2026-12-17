# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------
import os
import sys
import shutil
from pathlib import Path
from docutils import nodes
from sphinx_markdown_builder import MarkdownBuilder

# path setup (relevant for both local and read-the-docs builds)
docs_source_dir = os.path.dirname(__file__)
root_dir = os.path.dirname(os.path.dirname(docs_source_dir))
sys.path.insert(0, os.path.join(root_dir, "src"))
sys.path.append(docs_source_dir)
sys.path.append(root_dir)

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
project = "wavesim_comparison"
copyright = "2026, Ivo Vellekoop, and Swapnil Mache, University of Twente"
# author = "Swapnil Mache, Ivo M. Vellekoop"
release = "0.1.0-alpha"
html_title = "A solver-agnostic benchmarking tool for grid-based wave-equation solvers"

# -- latex configuration -----------------------------------------------------
latex_elements = {
    "preamble": r"""
        \usepackage{authblk}
     """,
    "maketitle": r"""
        \author[1,2]{Swapnil~Mache}
        \author[1*]{Ivo~M.~Vellekoop} 
        \affil[1]{University of Twente, Biomedical Photonic Imaging, TechMed Institute, P. O. Box 217, 7500 AE Enschede, The Netherlands}
        \affil[2]{Previously at: Rayfos Ltd., Winton House, Winton Square, Basingstoke, United Kingdom}
        \affil[*]{Corresponding author: i.m.vellekoop@utwente.nl}
        \publishers{%
            \normalfont\normalsize%
            \parbox{0.8\linewidth}{%
                \vspace{0.5cm}
                Abstract: Various grid-based numerical methods are used for wave propagation simulations. However, systematic benchmarking across different methods and implementations is lacking. In this work, we present an open-source, extendable benchmarking tool to systematically compare solver performance in terms of accuracy, runtime, and memory usage. We compared five open-source and one commercial solver based on the modified Born series (MBS), pseudospectral time-domain (PSTD), and finite-difference time-domain (FDTD) methods. We found that FDTD consistently performs very poorly: for a domain of size $24\times 24\times 24$~wavelengths, even a finely sampled simulation taking over 18.5 hours resulted in 10\% error, whereas PSTD and MBS reached an error of 1\% in 12 hours and 5 seconds, respectively. We conclude that MBS is superior for computing time-harmonic solutions, whereas PSTD can have an advantage for broadband simulations in cases where a high number of single-frequency simulations are required.
            }
        }
        \maketitle
    """,
    "tableofcontents": "",
    "makeindex": "",
    "printindex": "",
    "figure_align": "",
    "extraclassoptions": "notitlepage",
}
latex_docclass = {
    "manual": "scrartcl",
    "howto": "scrartcl",
}
latex_documents = [
    (
        "index_latex",
        "wavesim_benchmarks.tex",
        "A solver-agnostic benchmarking tool for grid-based wave-equation solvers",
        "",
        "howto",
    )
]
latex_toplevel_sectioning = "section"
bibtex_default_style = "unsrt"
bibtex_bibfiles = ["references.bib"]
numfig = True

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration
extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
    "sphinxcontrib.bibtex",
    "sphinx.ext.autosectionlabel",
    "sphinx_markdown_builder",
    "sphinx_gallery.gen_gallery",
]
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "acknowledgements.rst", "sg_execution_times.rst"]
master_doc = ""
include_patterns = ["**"]
napoleon_use_rtype = False
napoleon_use_param = True
typehints_document_rtype = False
latex_engine = "xelatex"
add_module_names = False
autodoc_preserve_defaults = True

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output
html_theme = "sphinx_rtd_theme"

# -- Options for sphinx-gallery ----------------------------------------------
# https://sphinx-gallery.github.io/stable/configuration.html
sphinx_gallery_conf = {
    "examples_dirs": "../../examples",  # path to your example scripts
    "ignore_pattern": "__init__.py|run_compare.sbatch|wavesimpro_logs.py",  # ignore files that match this pattern
    "gallery_dirs": "auto_examples",  # path to where to save gallery generated output
}


# -- Monkey-patch the MarkdownTranslator class to support citations ------------
def visit_citation(self, node):
    """Patch-in function for markdown builder to support citations."""
    id = node["ids"][0]
    self.add(f'<a name="{id}"></a>', prefix_eol=2)


def depart_citation(self, node):
    """Patch-in function for markdown builder to support citations."""
    pass


def visit_label(self, node):
    """Patch-in function for markdown builder to support citations."""
    self.add(f"[{node.astext()}]")
    raise nodes.SkipNode  # the label is fully written, so skip its children and the depart_label call


def setup(app):
    """Setup function for the Sphinx extension."""
    # register event handlers
    # app.connect("autodoc-skip-member", skip)
    app.connect("build-finished", build_finished)
    app.connect("builder-inited", builder_inited)
    app.connect("source-read", source_read)

    # monkey-patch the MarkdownTranslator class to support citations
    # TODO: this should be done in the markdown builder itself
    cls = MarkdownBuilder.default_translator_class
    cls.visit_citation = visit_citation
    cls.depart_citation = depart_citation
    cls.visit_label = visit_label


def source_read(app, docname, source):
    """Modify the source of the readme and conclusion files based on the builder."""
    if docname == "readme" or docname == "conclusion":
        if (app.builder.name == "latex") == (docname == "conclusion"):
            source[0] = source[0].replace("%endmatter%", ".. include:: acknowledgements.rst")
        else:
            source[0] = source[0].replace("%endmatter%", "")


def builder_inited(app):
    """Set the master document and exclude patterns based on the builder."""
    if app.builder.name == "html":
        exclude_patterns.extend(["conclusion.rst", "index_latex.rst", "index_markdown.rst"])
        app.config.master_doc = "index"
    elif app.builder.name == "latex":
        exclude_patterns.extend(["auto_examples/*", "index_markdown.rst", "index.rst", "api*"])
        app.config.master_doc = "index_latex"
    elif app.builder.name == "markdown":
        include_patterns.clear()
        include_patterns.extend(["readme.rst", "index_markdown.rst"])
        app.config.master_doc = "index_markdown"


def build_finished(app, exception):
    """Copy generated Markdown or remove the empty LaTeX author field."""
    if exception:
        return

    if app.builder.name == "markdown":
        # Copy the readme file to the root of the documentation directory.
        source_file = Path(app.outdir) / "readme.md"
        destination_dir = Path(app.confdir).parents[1] / "README.md"
        shutil.copy(source_file, destination_dir)

    elif app.builder.name == "latex":
        # The latex builder adds an empty author field to the title page.
        # This code removes it.
        # Define the path to the .tex file
        tex_file = Path(app.outdir) / "wavesim_benchmarks.tex"

        # Read the file
        with open(tex_file, "r") as file:
            content = file.read()

        # Remove \author{} from the file
        content = content.replace(r"\author{}", "")

        # Write the modified content back to the file
        with open(tex_file, "w") as file:
            file.write(content)
