"""Shared code of the numerical embeddings: argument checks, per-feature linear layer.

Ported from ``rtdl_num_embeddings`` 0.0.12 (Copyright 2023 Yandex LLC, Apache
License 2.0; see ``LICENSE.rtdl-num-embeddings`` in this folder).
Changes: keyword-only arguments with Kleros names, errors that name the fix, and a
per-feature linear layer that accepts any batch shape instead of exactly one batch dim.
"""

import math
from contextlib import AbstractContextManager, nullcontext

import torch
from torch import Tensor, nn


def check_int(name: str, label: str, value: object, minimum: int = 1) -> int:
    """Return ``value``, or raise if it is not an int >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} needs an int {label} >= {minimum}, got {value!r}")
    return value


def check_bool(name: str, label: str, value: object) -> bool:
    """Return ``value``, or raise if it is not a bool."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} needs {label}=True or {label}=False, got {value!r}")
    return value


def check_positive(name: str, label: str, value: object) -> float:
    """Return ``value`` as a float, or raise if it is not finite and > 0."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} needs a finite {label} > 0, got {value!r}")
    return float(value)


def check_input(name: str, x: object, num_features: int) -> Tensor:
    """Return ``x``, or raise if it is not of shape ``[B..., num_features]``."""
    if not isinstance(x, Tensor):
        raise ValueError(
            f"{name} expects a Tensor of shape [B..., num_features] = [B..., {num_features}], "
            f"got {type(x).__name__}; pass the numerical features as a tensor"
        )
    if x.ndim < 1 or x.shape[-1] != num_features:
        got = list(x.shape)
        fix = (
            f"build the layer with num_features={got[-1]}, or pass only its {num_features} "
            "numerical columns"
            if got
            else "add the feature dim, e.g. x.reshape(-1, 1)"
        )
        raise ValueError(
            f"{name} expects x of shape [B..., num_features] = [B..., {num_features}], one "
            f"column per numerical feature, got {got}; {fix}"
        )
    return x


def compute_dtype(*dtypes: torch.dtype) -> torch.dtype:
    """Return the promotion of ``dtypes`` and float32, for bins and phases (§8)."""
    out = torch.float32
    for dtype in dtypes:
        out = torch.promote_types(out, dtype)
    return out


def autocast_off(device_type: str) -> AbstractContextManager[object]:
    """Disable autocast on ``device_type``, only if it is enabled there (SPEC §8)."""
    if torch.is_autocast_enabled(device_type):
        return torch.autocast(device_type, enabled=False)
    return nullcontext()


class PerFeatureLinear(nn.Module):
    """``num_features`` separate linear layers, one for the embedding of each feature.

    Maps ``[B..., num_features, in_features]`` to ``[B..., num_features, out_features]``
    with one broadcast ``matmul``, which exports to ONNX ``MatMul``. The weights start
    uniform in ``(-1/sqrt(in_features), 1/sqrt(in_features))``, as ``_NLinear`` of
    ``rtdl_num_embeddings``, whose parameter names it keeps.
    """

    def __init__(
        self, num_features: int, in_features: int, out_features: int, bias: bool = True
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_features, in_features, out_features))
        self.bias: nn.Parameter | None = (
            nn.Parameter(torch.empty(num_features, out_features)) if bias else None
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Draw the weights uniform in ``±1/sqrt(in_features)``."""
        bound = self.weight.shape[-2] ** -0.5
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the layer of each feature to its embedding."""
        out = (x.to(self.weight.dtype).unsqueeze(-2) @ self.weight).squeeze(-2)
        return out if self.bias is None else out + self.bias

    def extra_repr(self) -> str:
        """Return the sizes shown by ``repr``."""
        n, i, o = self.weight.shape
        return f"num_features={n}, in_features={i}, out_features={o}, bias={self.bias is not None}"
