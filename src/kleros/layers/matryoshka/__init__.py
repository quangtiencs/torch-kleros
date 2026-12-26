"""Nested features: a linear layer whose nested input prefixes each give an output."""

from typing import TYPE_CHECKING

from kleros import _lazy

if not TYPE_CHECKING:
    # A submodule is an attribute once read, as when kleros.layers imported every file.
    __getattr__, __dir__ = _lazy.attach(__name__, {}, [])
