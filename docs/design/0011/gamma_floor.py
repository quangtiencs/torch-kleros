"""Addendum of design 0011: the float32 gamma score at a relative spread of 0.01.

Reruns A3 for the gamma head at a relative spread of 0.01 (the rows of ``accuracy.a3``)
and compares the error of the library's float32 score, row by row, with the change of
the score that rounding ``y`` to float32 alone causes: ``|2F(y) - 1| * |y| * 2**-24``,
since ``d CRPS / d y = 2F(y) - 1``. Both are relative to ``max(score, 1e-3 * scale)``,
as in A3. Then the absolute error of the float32 ``_math.gammainc`` in the bulk, shapes
300 to 1e5 and 6 standard deviations either side of the mean, against mpmath.

Run: python gamma_floor.py results/gamma_floor.json
"""

import json
import sys
from pathlib import Path

import mpmath
import numpy as np
import torch

from kleros import _math

sys.path.insert(0, str(Path(__file__).parent))
import accuracy  # noqa: E402  (after the path of this folder)


def bulk_gammainc() -> float:
    """Return the largest absolute error of the float32 ``gammainc`` in the bulk."""
    mpmath.mp.dps = 30
    worst = 0.0
    for a in np.geomspace(300, 1e5, 25):
        a32 = torch.tensor(a, dtype=torch.float32)
        for z in np.linspace(-6, 6, 49):
            x32 = (a32 + float(z) * a32.sqrt()).float()
            want = mpmath.gammainc(float(a32), 0, float(x32), regularized=True)
            worst = max(worst, abs(float(_math.gammainc(a32, x32)) - float(want)))
    return worst


def main() -> None:
    """Print the measurements, and write them to the file named by the first argument."""
    label, width, rows = "IndependentGamma", 1e-2, 20000
    head = accuracy.make(label)
    g = torch.Generator().manual_seed(2)
    p64 = accuracy.narrow_params(label, head, width, rows, g)
    y64 = head.sample(p64, generator=g)
    p32, y32, ref = accuracy.rounded(head, p64, y64)
    denominator = torch.maximum(ref, 1e-3 * accuracy.scale_of(p32))
    error = (head.crps(p32, y32).double() - ref).abs() / denominator
    cdf = head.cdf(accuracy.cast(p32, torch.float64), y32.double())
    floor = (2 * cdf - 1).abs() * y32.double().abs() * 2.0**-24 / denominator
    out = {
        "library": {"median": float(error.median()), "max": float(error.max())},
        "rounding of y": {"median": float(floor.median()), "max": float(floor.max())},
        "share above twice the rounding": float((error > 2 * floor).double().mean()),
        "gammainc float32, bulk, absolute": bulk_gammainc(),
    }
    print(json.dumps(out, indent=2))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
