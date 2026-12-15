"""P2: energy score from m samples vs closed-form CRPS (energy score in 1-D = CRPS).

Pair sums use the sorted-sample identity sum_ij |x_i - x_j| = 2 sum_k (2k - m - 1) x_(k).
"""
import math, torch
torch.manual_seed(0)
n = 4000
mu, sigma = torch.zeros(n, dtype=torch.float64), torch.ones(n, dtype=torch.float64)
y = torch.randn(n, dtype=torch.float64) * 1.3
z = (y - mu) / sigma
pdf = torch.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
crps = sigma * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))
for m in (10, 50, 200, 1000):
    x = mu + sigma * torch.randn(m, n, dtype=torch.float64)
    t1 = (x - y).abs().mean(0)
    xs = x.sort(0).values
    k = torch.arange(1, m + 1, dtype=torch.float64)[:, None]
    pair = 2 * ((2 * k - m - 1) * xs).sum(0)
    fair = t1 - pair / (2 * m * (m - 1))
    biased = t1 - pair / (2 * m * m)
    rel = lambda e: ((e - crps).mean() / crps.mean()).item()
    sd = ((fair - crps).std() / crps.mean()).item()
    print(f"m={m:5}: mean rel. bias fair {rel(fair):+.4f} biased {rel(biased):+.4f}; per-row rel. sd {sd:.3f}")
