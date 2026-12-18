"""Sphinx configuration of the torch-kleros documentation."""

import sys
from pathlib import Path

import kleros

sys.path.insert(0, str(Path(__file__).parent))  # for _gallery_order

project = "torch-kleros"
author = "torch-kleros developers"
copyright = "2026, torch-kleros developers"
release = kleros.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.extlinks",
    "numpydoc",
    "sphinx_gallery.gen_gallery",
]

exclude_patterns = ["_build", "design", "**.ipynb_checkpoints"]
templates_path = ["_templates"]
html_static_path = ["_static"]
html_theme = "pydata_sphinx_theme"
html_title = "torch-kleros"
html_logo = "_static/torch_kleros_mark.png"
html_favicon = "_static/favicon.png"
html_theme_options = {
    "logo": {"text": "torch-kleros"},
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/quangtiencs/torch-kleros",
            "icon": "fa-brands fa-github",
        },
    ],
}
html_context = {"default_mode": "light"}  # the reader can still switch to dark
default_role = "literal"

autosummary_generate = True
autodoc_typehints = "none"  # numpydoc documents the types
# Class pages come from _templates/autosummary/class.rst: they show what heads inherit from
# DistributionHead, but not the torch.nn.Module API.

numpydoc_show_class_members = False
numpydoc_class_members_toctree = False
# Every check, except GL01: the AGENTS.md template puts the summary on the opening line.
numpydoc_validation_checks = {"all", "GL01"}
numpydoc_validation_exclude = {
    r"\.extra_repr$",  # torch.nn.Module hook, documented by torch
    r"\.__repr__$",
    r"\.__init__$",  # constructors are documented in the class docstring
}
numpydoc_xref_param_type = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
}

extlinks = {
    "doi": ("https://doi.org/%s", "doi:%s"),
    "arxiv": ("https://arxiv.org/abs/%s", "arXiv:%s"),
}

sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/plot_",
    "download_all_examples": False,
    "remove_config_comments": True,
    "within_subsection_order": "_gallery_order.FeaturedFirst",  # featured first
}


def _escape_shapes(app, what, name, obj, options, lines):
    """Escape ``*`` in "of shape (*batch_shape, ...)" types, which reST reads as emphasis.

    Docstrings keep the AGENTS.md notation; this runs before numpydoc parses them.
    """
    for i, line in enumerate(lines):
        if "of shape" in line and "*" in line and "``" not in line:
            lines[i] = line.replace("(*", r"(\*").replace(", *", r", \*")


def setup(app):
    app.connect("autodoc-process-docstring", _escape_shapes, priority=100)
