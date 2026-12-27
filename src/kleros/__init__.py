"""Probabilistic layers for PyTorch.

Distribution heads map a network's output to the distribution parameters of ``p(y | x)``.
They train with the negative log likelihood and export to deterministic ONNX graphs.
Bayesian modules learn a posterior over their own weights and train with the ELBO.
"""

from typing import TYPE_CHECKING

from kleros import _lazy
from kleros._version import __version__

if TYPE_CHECKING:
    from kleros import constraints, infer, layers, losses, metrics, serving

__all__ = ["__version__", "constraints", "infer", "layers", "losses", "metrics", "serving"]

# Where each name lives: its file is imported when the name is first read (kleros._lazy).
_WHERE = {
    "constraints": "kleros.constraints",
    "infer": "kleros.infer",
    "layers": "kleros.layers",
    "losses": "kleros.losses",
    "metrics": "kleros.metrics",
    "serving": "kleros.serving",
}

if not TYPE_CHECKING:
    __getattr__, __dir__ = _lazy.attach(__name__, _WHERE, __all__)
