"""Training check: an MLP-free head (one constant input) learns alpha and beta.

Draws 4000 targets from 2 + 0.5 * S0(alpha, beta) for three (alpha, beta), then trains
loc, scale, alpha and beta by Adam on the NLL for 300 steps, from the default start and from
McCulloch's estimates. Prints the learned values, the final loss and the time per step.
About 20 minutes on one CPU core.
"""

import time

import torch

import kleros
from kleros.layers.heads import _stable as S

torch.manual_seed(0)
n = 4000
for true_a, true_b in [(1.3, 0.5), (0.8, -0.4), (1.9, 0.0)]:
    g = torch.Generator().manual_seed(1)
    cpu = torch.device("cpu")
    u = kleros._math.open_uniform((n,), torch.float64, cpu, g)
    w = -torch.log(kleros._math.open_uniform((n,), torch.float64, cpu, g))
    a = torch.full((n,), true_a, dtype=torch.float64)
    b = torch.full((n,), true_b, dtype=torch.float64)
    y = (2.0 + 0.5 * S.standard_sample(a, b, u, w)).float()[:, None]
    for init in ("default", "mcculloch"):
        head = kleros.layers.IndependentStable(event_shape=1)
        head.estimate_target_stats_(y)
        msg = ""
        if init == "mcculloch":
            t = time.time()
            head.estimate_alpha_beta_(y)
            msg = f"start {head.alpha.item():.3f},{head.beta.item():.3f} ({time.time() - t:.1f}s)"
        model = torch.nn.Sequential(torch.nn.Linear(1, head.input_size), head)
        opt = torch.optim.Adam(model.parameters(), lr=0.03)
        x = torch.ones(n, 1)
        t = time.time()
        for _ in range(300):
            opt.zero_grad()
            loss = head.nll(model(x), y).mean()
            loss.backward()
            opt.step()
        dt = (time.time() - t) / 300
        print(
            f"truth ({true_a},{true_b}) init {init}: alpha {head.alpha.item():.3f} "
            f"beta {head.beta.item():.3f} loss {loss.item():.4f}; {dt * 1e3:.0f} ms/step "
            f"for {n} rows {msg}"
        )
