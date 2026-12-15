"""Side checks quoted in NOTES.md: psi(x) = log(x B(1/2, x)) and the float32 cdf error.

1. ``beta._psi`` against mpmath, float32 and float64, x from 1e-6 to 20.
2. ``_math.betainc`` in float32 against scipy (float64) on the same rounded inputs:
   largest absolute error over 400 quantiles, per (phi, mu).
"""
import mpmath as mp
import numpy as np
import scipy.special as sc
import torch

import beta as B
from kleros import _math

print("| x | psi f32, relative | psi f64, relative |")
print("|---|---|---|")
for x in [1e-6, 1e-3, 0.1, 0.24, 0.26, 0.9, 1.1, 20.0]:
    ref = float(mp.log(x * mp.beta(0.5, x)))
    e = [abs(B._psi(torch.tensor([x], dtype=dt)).item() - ref) / abs(ref) for dt in (torch.float32, torch.float64)]
    print(f"| {x:g} | {e[0]:.1e} | {e[1]:.1e} |")
print()
print("| phi | mu | F f32, largest absolute error |")
print("|---|---|---|")
for phi in [0.01, 1.0, 100.0, 1e3, 1e4, 1e5, 1e6]:
    for mu in [0.5, 1e-3]:
        a = np.float64(np.float32(mu * phi))
        b = np.float64(np.float32((1 - mu) * phi))
        y = sc.betaincinv(a, b, np.linspace(0.01, 0.99, 400)).astype(np.float32)
        y = y[(y > np.finfo(np.float32).tiny) & (y < 1)]
        if y.size == 0:
            print(f"| {phi:g} | {mu:g} | - (every quantile below the float32 range) |")
            continue
        x = torch.tensor(y)
        f = _math.betainc(torch.full_like(x, a), torch.full_like(x, b), x, 1 - x).double().numpy()
        print(f"| {phi:g} | {mu:g} | {np.max(np.abs(f - sc.betainc(a, b, y.astype(np.float64)))):.1e} |")
