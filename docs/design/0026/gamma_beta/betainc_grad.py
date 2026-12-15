"""Accuracy of the autograd derivative of kleros._math.betainc in the target and in a.

dF/dx against the beta density (scipy, float64) and dF/da float32 against float64, on 400
quantiles from 0.01 to 0.99. The beta score's gradients inherit these errors through the
(y - mu)(2F - 1) term.
"""
import numpy as np
import scipy.special as sc
import torch

from kleros import _math

print("| phi | mu | dF/dx f32, relative | dF/dx f64, relative | dF/da f32 vs f64, absolute | max abs dF/da |")
print("|---|---|---|---|---|---|")
for phi, mu in [(0.01, 0.5), (10.0, 0.1), (10.0, 0.5), (100.0, 0.3), (1e4, 0.5), (1e6, 0.5)]:
    a, b = mu * phi, (1 - mu) * phi
    y = sc.betaincinv(a, b, np.linspace(0.01, 0.99, 400)).clip(1e-30, 1 - 1e-7)
    y = y.astype(np.float32).astype(np.float64)
    res = []
    for dt in (torch.float32, torch.float64):
        x = torch.tensor(y, dtype=dt).requires_grad_()
        ta = torch.full_like(x, a).requires_grad_()
        tb = torch.full_like(x, b)
        f = _math.betainc(ta, tb, x, 1 - x)
        gx, ga = torch.autograd.grad(f.sum(), (x, ta))
        res.append((gx.double().numpy(), ga.double().numpy()))
    dens = np.exp((a - 1) * np.log(y) + (b - 1) * np.log1p(-y) - sc.betaln(a, b))
    print(
        f"| {phi:g} | {mu:g} | {np.max(np.abs(res[0][0] / dens - 1)):.1e} | "
        f"{np.max(np.abs(res[1][0] / dens - 1)):.1e} | {np.max(np.abs(res[0][1] - res[1][1])):.1e} | "
        f"{np.max(np.abs(res[1][1])):.1e} |"
    )
