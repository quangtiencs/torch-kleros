"""P1: PIT of a correctly specified count model: plain F(y) vs randomised (Czado et al. 2009)."""
import torch
from scipy import stats
torch.manual_seed(0)
for rate in (0.3, 3.0, 30.0):
    n = 20000
    lam = torch.full((n,), rate, dtype=torch.float64)
    y = torch.poisson(lam)
    d = torch.distributions.Poisson(lam)
    def cdf(k):
        return torch.special.gammaincc(k + 1, lam).where(k >= 0, torch.zeros_like(k))
    plain = cdf(y)
    lo = cdf(y - 1)
    rand = lo + torch.rand(n, dtype=torch.float64) * (plain - lo)
    ks_p = stats.kstest(plain.numpy(), "uniform").statistic
    ks_r = stats.kstest(rand.numpy(), "uniform").statistic
    print(f"rate {rate:5}: KS plain {ks_p:.3f}  randomised {ks_r:.4f}  (KS 95% crit {1.36/n**0.5:.4f})")
