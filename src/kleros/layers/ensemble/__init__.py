"""Ensemble layers: one module that holds the networks of an ensemble, its members."""

from typing import TYPE_CHECKING

from kleros import _lazy

if not TYPE_CHECKING:
    # A submodule is an attribute once read, as when kleros.layers imported every file.
    __getattr__, __dir__ = _lazy.attach(__name__, {}, [])
