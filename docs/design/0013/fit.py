"""G: does the scale link change how fast a learned df converges? Links A, B, C of proto.py.

A small MLP gives ``loc`` and a positive output; one ``theta`` per head gives ``nu``
(starting at 5). Data: ``y = sin(2x) + (0.3 + 0.2|x|) * eps`` with ``eps`` Student-t of
``true_nu`` (``inf``: normal), 4000 training rows, 20000 test rows. Adam, batch 256.
For every link, ``true_nu`` and seed: the test NLL and ``nu`` every 50 steps.
"""

import json
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from proto import log_prob, nu_from_theta, scale_from, theta_from_nu

STEPS = 4000
EVERY = 50
LR = 3e-3
BATCH = 256


def data(true_nu: float, n: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    """Return ``x``, ``y`` and the true scale of ``n`` rows."""
    x = torch.rand(n, 1, generator=generator) * 6 - 3
    if math.isinf(true_nu):
        eps = torch.randn(n, 1, generator=generator)
    else:
        z = torch.randn(n, 1, generator=generator)
        g = torch._standard_gamma(torch.full((n, 1), true_nu / 2), generator=generator) * 2
        eps = z / torch.sqrt(g / true_nu)
    scale = 0.3 + 0.2 * x.abs()
    return x, torch.sin(2 * x) + scale * eps, scale


def run(link: str, true_nu: float, seed: int) -> dict[str, object]:
    """Train one model and return its traces of test NLL and ``nu``."""
    g = torch.Generator().manual_seed(1000 + seed)
    x, y, _ = data(true_nu, 4000, g)
    xt, yt, st = data(true_nu, 20000, torch.Generator().manual_seed(9))
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
    theta = nn.Parameter(torch.tensor(theta_from_nu(5.0)))
    opt = torch.optim.Adam([*net.parameters(), theta], lr=LR)

    def nll(xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        out = net(xb)
        nu = nu_from_theta(theta)
        scale = scale_from(link, F.softplus(out[:, 1:]) + 1e-6, nu)
        return -log_prob(yb, out[:, :1], scale, nu).mean()

    gen = torch.Generator().manual_seed(seed)
    trace_nll, trace_nu = [], []
    for step in range(STEPS + 1):
        if step % EVERY == 0:
            with torch.no_grad():
                trace_nll.append(float(nll(xt, yt)))
                trace_nu.append(float(nu_from_theta(theta)))
        if step == STEPS:
            break
        idx = torch.randint(0, len(y), (BATCH,), generator=gen)
        opt.zero_grad()
        nll(x[idx], y[idx]).backward()
        opt.step()
    return {"link": link, "true_nu": true_nu, "seed": seed, "nll": trace_nll, "nu": trace_nu}


def main(path: str) -> None:
    """Run every link, true ``nu`` and seed, and write the traces to ``path``."""
    runs = []
    for true_nu in (2.5, 4.0, 10.0, 30.0, math.inf):
        for link in ("A", "B", "C"):
            for seed in range(3):
                r = run(link, true_nu, seed)
                runs.append(r)
                print(
                    link, true_nu, seed, round(r["nll"][-1], 4), round(r["nu"][-1], 2), flush=True
                )
    with open(path, "w") as f:
        json.dump(
            {"steps": STEPS, "every": EVERY, "lr": LR, "batch": BATCH, "runs": runs},
            f,
            allow_nan=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])
