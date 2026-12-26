"""Numerical embeddings: each scalar feature of a tabular input becomes a vector."""

from typing import TYPE_CHECKING

from kleros import _lazy

if not TYPE_CHECKING:
    # A submodule is an attribute once read, as when kleros.layers imported every file.
    __getattr__, __dir__ = _lazy.attach(__name__, {}, [])
