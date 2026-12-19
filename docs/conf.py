"""Sphinx configuration."""

from lconrg import __version__

project = "LCONRG"
author = "Ross Moffat"
copyright = f"2022–2026, {author}"
release = __version__
version = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",
    "sphinx_click",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "implementation-plan.md"]

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["lconrg-docs.css"]
html_theme_options = {
    "header_links_before_dropdown": 5,
    "navbar_align": "left",
    "logo": {"text": "LCONRG"},
    "navbar_persistent": ["search-button"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "github_url": "https://github.com/rossmoffat/lconrg",
    "show_toc_level": 2,
}

autoclass_content = "both"
autodoc_member_order = "bysource"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
