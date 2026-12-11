import os
import sys

sys.path.insert(0, os.path.abspath("../.."))

project = "GAT-GAN"
copyright = "2026, GAT-GAN developers"
author = "GAT-GAN developers"
release = "1.0"

extensions = [
    "myst_parser",
    "nbsphinx",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "**.ipynb_checkpoints"]

autodoc_mock_imports = [
    "tensorflow",
    "rpy2",
    "ot",
    "torch",
    "scanpy",
    "anndata",
]

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
