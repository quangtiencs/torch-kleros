"""The version of torch-kleros, which hatch reads for the package.

A file of its own, so that a release changes no file that a test imports under Bazel:
``bazel/pytest_main.py`` puts a fixed version in its place (design 0044).
"""

__version__ = "0.24.3"
