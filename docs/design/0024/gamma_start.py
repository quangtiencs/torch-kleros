"""Gamma quantiles for small shapes in the upper tail (design 0024, Q3).

``python gamma_start.py`` prints, for shapes 1e-3 to 316 and levels in ``[1e-4, 1 - 1e-4]``
("served") and beyond ("far": 1e-12 to 1 - 1e-12 in float64, 1e-7 to 1 - 1e-7 in float32),
the largest relative error of ``x`` and of the tail ``min(q, 1 - q)`` against SciPy, and
the ONNX nodes of the exported head, for three variants of the six Newton steps in
``log x``:

- "Wilson-Hilferty": the start of 0.16.0;
- "right-tail start": below a shape of 1 and above the median, the root of the asymptote
  ``Q(k, x) ~ x^(k-1) e^-x / Gamma(k)`` (an upper bound of ``Q`` there) where it lies
  beyond Wilson-Hilferty, by three fixed-point steps ``x = L + (k - 1) log x``;
- "log-pair residual": that start, and Newton on ``log P - log q`` below the median and
  ``log(1 - q) - log Q`` above, from ``_math.log_gammainc_pair``.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from scipy import special

import kleros
import kleros.layers.heads.gamma as gamma_module
from kleros import _math


def wilson_hilferty(k: torch.Tensor, q: torch.Tensor, z: torch.Tensor | None) -> torch.Tensor:
    """The start of 0.16.0 in ``log x``."""
    if z is None:
        z = _math.ndtri(q, 1 - q)
    cube = 1 - 1 / (9 * k) + z / (3 * torch.sqrt(k))
    positive = cube > 0
    wh = torch.log(k) + 3 * torch.log(torch.where(positive, cube, torch.ones_like(cube)))
    return torch.where(positive, wh, (torch.log(q) + _math.lgamma(k + 1)) / k)


def right_tail(k: torch.Tensor, q: torch.Tensor, z: torch.Tensor | None) -> torch.Tensor:
    """Wilson-Hilferty, or the right-tail asymptote where it lies beyond it."""
    wh = wilson_hilferty(k, q, z)
    big_l = -(torch.log1p(-q) + _math.lgamma(k))
    x = big_l.clamp(min=1.0)
    for _ in range(3):
        x = (big_l + (k - 1) * torch.log(x)).clamp(min=1.0)
    use = (q > 0.5) & (k < 1) & (big_l > 1) & (torch.log(x) > wh)
    return torch.where(use, torch.log(x), wh)


def variant(start, log_pair: bool):
    """A replacement of ``IndependentGamma._quantile_at``."""

    def quantile_at(self, p, q, z=None):
        k, scale = p["concentration"][..., None], p["scale"][..., None]
        log_scale = torch.log(scale)
        log_lo = log_scale + (torch.log(q) + _math.lgamma(k + 1)) / k + math.log1p(-1e-6)
        log_hi = log_scale + torch.log(k + torch.sqrt(k) * torch.sqrt(q / (1 - q)))
        log_lo = torch.minimum(log_lo, log_hi)
        k = k.expand_as(log_hi)
        gammainc = _math.gammainc_at(k)
        log_norm = 0.5 * torch.log(k) - _math.LOG_SQRT_2PI - _math.stirling_rem(k)
        upper = q > 0.5

        def cdf(t):
            return gammainc(torch.exp(t - log_scale))

        def fn(t):
            x = torch.exp(t - log_scale)
            log_dens = log_norm - k * _math.phi_ratio(x, k)
            if not log_pair:
                return gammainc(x) - q, torch.exp(log_dens)
            log_p, log_q = _math.log_gammainc_pair(k, x)
            g = torch.where(upper, torch.log1p(-q) - log_q, log_p - torch.log(q))
            return g, torch.exp(log_dens - torch.where(upper, log_q, log_p))

        s = log_scale + start(k, q, z)
        return torch.exp(_math.newton_root(fn, cdf, log_lo, log_hi, q, s, 6))

    return quantile_at


def errors(dtype: torch.dtype, levels: list[float]) -> tuple[float, float]:
    """Largest relative error of x and of the tail over the shapes."""
    head = kleros.layers.IndependentGamma()
    worst_x = worst_tail = 0.0
    lv = np.array(levels)
    tail = np.minimum(lv, 1 - lv)
    for k in np.logspace(-3, 2.5, 56):
        p = {"concentration": torch.tensor([k], dtype=dtype), "scale": torch.tensor([1.0], dtype=dtype)}
        got = head.quantiles(p, levels).double().numpy()[0]
        ref = np.where(lv <= 0.5, special.gammaincinv(k, lv), special.gammainccinv(k, 1 - lv))
        ok = ref > torch.finfo(dtype).tiny * 1e6  # quantiles that the dtype represents
        got_tail = np.where(lv > 0.5, special.gammaincc(k, got), special.gammainc(k, got))
        if ok.any():
            worst_x = max(worst_x, np.max(np.abs(got / ref - 1)[ok]))
            worst_tail = max(worst_tail, np.max((np.abs(got_tail - tail) / tail)[ok]))
    return worst_x, worst_tail


def nodes() -> int:
    """ONNX nodes of an exported head (mean, q0.5, q0.9)."""
    head = kleros.layers.IndependentGamma(event_shape=1)
    model = torch.nn.Sequential(torch.nn.Linear(4, head.input_size), head).eval()
    path = Path(tempfile.mkdtemp()) / "m.onnx"
    kleros.serving.export_onnx(model, torch.randn(8, 4), path)
    return len(onnx.load(path).graph.node)


def main() -> None:
    """Print the three variants."""
    served = [1e-4, 1e-3, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999]
    far = {torch.float64: [1e-12, 1e-8, 1 - 1e-6, 1 - 1e-8, 1 - 1e-10, 1 - 1e-12],
           torch.float32: [1e-7, 1 - 1e-6, 1 - 1e-7]}
    original = gamma_module.IndependentGamma._quantile_at
    variants = {
        "Wilson-Hilferty": variant(wilson_hilferty, False),
        "right-tail start": variant(right_tail, False),
        "log-pair residual": variant(right_tail, True),
        "library": original,
    }
    for name, fn in variants.items():
        gamma_module.IndependentGamma._quantile_at = fn
        row = [f"{nodes():>5} nodes"]
        for dtype in (torch.float64, torch.float32):
            for label, levels in (("served", served), ("far", far[dtype])):
                wx, wt = errors(dtype, levels)
                row.append(f"{str(dtype)[6:]} {label}: x {wx:.0e}, tail {wt:.0e}")
        print(f"{name:<18}", " | ".join(row), flush=True)
    gamma_module.IndependentGamma._quantile_at = original


if __name__ == "__main__":
    main()
