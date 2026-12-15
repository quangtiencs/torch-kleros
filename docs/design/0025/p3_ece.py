"""P3: binned ECE of a perfectly calibrated binary predictor (true ECE = 0)."""
import torch
torch.manual_seed(0)
def ece(p, y, bins, mass):
    if mass:
        edges = torch.quantile(p, torch.linspace(0, 1, bins + 1, dtype=p.dtype))
    else:
        edges = torch.linspace(0, 1, bins + 1, dtype=p.dtype)
    idx = torch.bucketize(p, edges[1:-1])
    out = 0.0
    for b in range(bins):
        s = idx == b
        if s.any():
            out += s.float().mean() * (p[s].mean() - y[s].float().mean()).abs()
    return out.item()
for n in (500, 2000, 10000, 100000):
    res = {}
    for mass in (False, True):
        for bins in (10, 15):
            v = []
            for _ in range(50):
                p = torch.distributions.Beta(1.0, 4.0).sample((n,)).double()  # skewed confidences
                y = torch.rand(n, dtype=torch.float64) < p
                v.append(ece(p, y, bins, mass))
            res[("mass" if mass else "width", bins)] = sum(v) / len(v)
    print(f"n={n:6}: " + "  ".join(f"{k[0]}{k[1]} {v:.4f}" for k, v in res.items()))
