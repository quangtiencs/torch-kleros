"""P1b — float32 score error of direct, centred-expanded and plain-expanded distances."""

import torch

from p import fitted_gp
from sgp import SparseGP

torch.set_num_threads(2)


def centred(gp):
    def kern(a, b, ls, os):
        c = gp.Z.detach().to(a.dtype).mean(0)
        a, b = a - c, b - c
        d2 = (a**2).sum(-1)[..., :, None] - 2 * a @ b.transpose(-1, -2) + (b**2).sum(-1)[..., None, :]
        return os[..., None, None] * torch.exp(-0.5 * d2.clamp_min(0) / ls[..., None, None] ** 2)

    return kern


def plain_expanded(a, b, ls, os):
    d2 = (a**2).sum(-1)[..., :, None] - 2 * a @ b.transpose(-1, -2) + (b**2).sum(-1)[..., None, :]
    return os[..., None, None] * torch.exp(-0.5 * d2.clamp_min(0) / ls[..., None, None] ** 2)


for offset in (0.0, 100.0, 1000.0):
    for ls_div in (1, 10):
        gp, X, g = fitted_gp(offset=offset)
        with torch.no_grad():
            gp.raw_ls.copy_(torch.log(torch.expm1(gp.lengthscale() / ls_div)))
        x = X[:2000] + 0.3 * torch.randn(2000, 128, generator=g, dtype=torch.float64)
        with torch.no_grad():
            m64, v64, s0 = gp(x)
            row = []
            for form in ("direct", "centred", "expanded"):
                g32 = SparseGP(128, 1, gp.M).float()
                g32.load_state_dict({k: v.float() for k, v in gp.state_dict().items()})
                if form == "centred":
                    g32._kernel = centred(g32)
                if form == "expanded":
                    g32._kernel = plain_expanded
                m32, v32, s032 = g32(x.float())
                err = ((v32 / s032).double() - v64 / s0).abs().max()
                row.append(f"{form}: mean {(m32.double() - m64).abs().max():.1e} score {err:.1e}")
        print(f"offset {offset:6} ls/{ls_div:2} | " + " | ".join(row))
