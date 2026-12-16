"""Error budget of kleros' stable head: float64 vs mpmath, float32 vs float64."""
import glob, json, math, sys, time
import torch
from kleros.layers.heads import _stable as S

here = sys.argv[1] if len(sys.argv) > 1 else 'results'
recs = json.load(open(f'{here}/grid_ref.json'))
recs += json.load(open(f'{here}/near1_ref.json'))
recs = [r for r in recs if abs(r['b']) <= 0.99 and abs(r['x']) <= 1e3 and math.isfinite(r['lp'])]
T = lambda k, dt: torch.tensor([r[k] for r in recs], dtype=dt)
q = lambda v, p: torch.quantile(v, p).item()
a, b, x = T('a', torch.float64), T('b', torch.float64), T('x', torch.float64)
lp = S.standard_log_prob(a, b, x)
e = (lp - T('lp', torch.float64)).abs()
print(f'f64 vs mpmath n={len(recs)}: log density median {e.median():.1e} p99 {q(e,.99):.1e} max {e.max():.1e}')
C = [i for i, r in enumerate(recs) if 'cdf' in r and min(r['cdf'], r['sf']) > 0]
lo, up = S.standard_tails(a, b, x)
small = torch.tensor([min(recs[i]['cdf'], recs[i]['sf']) for i in C], dtype=torch.float64)
got = torch.stack([lo[i] if recs[i]['cdf'] < recs[i]['sf'] else up[i] for i in C])
rc = ((got - small) / small).abs()
print(f'f64 vs mpmath n={len(C)}: smaller tail rel median {rc.median():.1e} p99 {q(rc,.99):.1e} max {rc.max():.1e}')

g = torch.Generator().manual_seed(0)
n = 20000
a = 0.25 + 1.75 * torch.rand(n, generator=g, dtype=torch.float64)
b = (2 * torch.rand(n, generator=g, dtype=torch.float64) - 1) * 0.99
z = torch.sign(torch.rand(n, generator=g, dtype=torch.float64) - 0.5) * 10 ** (6 * torch.rand(n, generator=g, dtype=torch.float64) - 3)
a32, b32, z32 = a.float(), b.float(), z.float()
a, b, z = a32.double(), b32.double(), z32.double()
r64 = S.standard_log_prob(a, b, z)
t = time.perf_counter(); r32 = S.standard_log_prob(a32, b32, z32); t32 = time.perf_counter() - t
e = (r32.double() - r64).abs()
print(f'f32 vs f64 n={n}: log density median {e.median():.1e} p99 {q(e,.99):.1e} max {e.max():.1e}  ({t32 / n * 1e6:.1f} us/elem f32)')
lo64, up64 = S.standard_tails(a, b, z)
lo32, up32 = S.standard_tails(a32, b32, z32)
ef = (lo32.double() - lo64).abs()
sm = torch.minimum(lo64, up64)
gs = torch.where(lo64 < up64, lo32.double(), up32.double())
rs = ((gs - sm) / sm).abs()
print(f'f32 vs f64: cdf abs max {ef.max():.1e}; smaller tail rel median {rs.median():.1e} p99 {q(rs,.99):.1e} max {rs.max():.1e}')
t = time.perf_counter(); S.standard_log_prob(a, b, z); t64 = time.perf_counter() - t
print(f'time f64 {t64 / n * 1e6:.1f} us/elem')
