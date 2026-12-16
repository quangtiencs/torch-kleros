"""Probabilistic layers for PyTorch.

Distribution heads map a network's output to the distribution parameters of ``p(y | x)``.
They train with the negative log likelihood and export to deterministic ONNX graphs.
Bayesian modules learn a posterior over their own weights and train with the ELBO.
"""

from kleros import constraints, infer, layers, losses, metrics, serving

__version__ = "0.20.0"

__all__ = ["__version__", "constraints", "infer", "layers", "losses", "metrics", "serving"]
