# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
import os
import sys
import sphinx.ext.autodoc
sphinx.ext.autodoc.DEBUG = True
sys.path.insert(0, os.path.abspath('..'))  # remonte d’un dossier depuis docs/

project = 'A2RL_Stage'
copyright = '2025, BARSOT Thomas'
author = 'BARSOT Thomas'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = ['sphinx.ext.autodoc',
              'sphinx.ext.napoleon',
              'sphinx.ext.autosummary',]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

autodoc_member_order = 'bysource'   # Pour garder l’ordre dans le code
autodoc_typehints = 'description'   # Met les types dans la docstring, pas dans la signature
autodoc_default_options = {
    'members': True,
    'undoc-members': True,
    'show-inheritance': True,
    'inherited-members': True,
}

autodoc_mock_imports = ["rclpy", "rclpy.serialization","rosbag2_py", "autonoma_msgs", "sensor_msgs", "cv_bridge","rtmaps", "rtmaps.types", "mmdet", "mmcv", "mmengine"]
# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'alabaster'
html_theme_options = {
    'sidebar_width': '500px',  # par défaut 220px, tu peux augmenter
    'page_width': '1500px',    # optionnel pour augmenter la page globale
}
locale_dirs = []
language = 'en'
suppress_warnings = ['ref.ref']
