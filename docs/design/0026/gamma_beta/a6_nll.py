"""A6 reference: the same raw-gradient measurement for the heads' own NLL."""
import torch
import kleros
from common import F32, F64
import weibull as W
import beta as B

for name, crps in (("IndependentWeibull", lambda p, y: W.crps_weibull(p["scale"], p["concentration"], y)),
                   ("IndependentBeta", lambda p, y: B.crps_beta(p["proportion"], p["concentration"], y))):
    for spread in (1.0, 3.0):
        g = torch.Generator().manual_seed(5)
        head = getattr(kleros.layers, name)()
        raw32 = spread * torch.randn(20000, head.input_size, generator=g)
        res = {"nll": [], "crps": []}
        y32 = None
        for dt in (F32, F64):
            h = getattr(kleros.layers, name)().to(dt)
            for key in res:
                raw = raw32.to(dt).clone().requires_grad_()
                p = h(raw)
                if y32 is None:
                    y32 = h.sample(p, generator=g)
                loss = -h.log_prob(p, y32.to(dt)) if key == "nll" else crps(p, y32.to(dt))
                loss.sum().backward()
                res[key].append(raw.grad.double())
        ok = torch.isfinite(res["nll"][1]).all(-1) & torch.isfinite(res["crps"][1]).all(-1)
        if name == "IndependentWeibull":
            k = h(raw32.double())["concentration"]
            ok &= torch.lgamma(1 + 1 / k) < 69  # mean / scale below 1e30
        for key, (g32, g64) in res.items():
            e = ((g32 - g64).abs() / (1 + g64.abs()))[ok]
            print(f"{name} s={spread:g} {key}: {e.nan_to_num(1e30).max().item():.1e}  non-finite f32 {int((~torch.isfinite(g32[ok])).sum())}  rows {int(ok.sum())}")
