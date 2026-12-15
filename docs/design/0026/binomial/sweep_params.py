"""Sweep of the map scale gamma and the window tail for the binomial form (float64)."""
import math, numpy as np, torch
import proto
from proto import binomial_crps, ref_binomial_many, rel_err, F64

def rows_for(L):
    rows, ref = [], []
    for n in np.unique(np.round(np.exp(np.linspace(0, math.log(1e7), 36))).astype(int)):
        n = int(n)
        for eta in np.concatenate([np.linspace(-25, 25, 41), [-0.3, 0.0, 0.2]]):
            eta = float(eta); p = 1 / (1 + math.exp(-eta)); mu, var = n * p, n * p * (1 - p)
            h = L / 3 + math.sqrt((L / 3) ** 2 + 2 * L * var)
            lo, hi = max(0.0, math.ceil(mu - h)), min(math.floor(mu + h), n)
            ys = sorted({lo, hi, lo + 1, hi - 1, float(round(mu)), round(mu) + 0.5})
            ys = [y for y in ys if -1 <= y <= n + 1]
            ref += ref_binomial_many(n, eta, ys); rows += [(n, eta, y) for y in ys]
    return rows, np.array(ref)

for L in (20.0, 37.0):
    rows, ref = rows_for(L)
    eta = torch.tensor([r[1] for r in rows], dtype=F64); nn = torch.tensor([float(r[0]) for r in rows], dtype=F64); yy = torch.tensor([r[2] for r in rows], dtype=F64)
    for gamma in (1.5, 2.0, 2.5, 3.0):
        out = []
        for nodes in (20, 24, 32, 40, 48):
            v = binomial_crps(eta, nn, yy, nodes=nodes, gamma=gamma, tail_log=L).numpy()
            out.append(f"{nodes}: {rel_err(v, ref, 1e-300 + 0 * ref).max():.1e}")
        print(f"tail_log={L} gamma={gamma}: " + ", ".join(out), flush=True)
