"""N: numerics of the Matérn kernels in the sparse GP heads.

N1: gradients when a feature equals an inducing point (init_inducing_ puts them on
training rows), with and without the floor of d2 before the square root.
N2: float32 against float64 outputs of the head, features offset by 0 and by 1000.
N3: condition number of K_ZZ after init_inducing_, and float32 Cholesky failures
with the float32 jitter (the MPS path).
"""

import json
import sys

import torch

import proto
from proto import KINDS, GPReg, gp_head, kernel

out: dict = {"N1": {}, "N2": {}, "N3": {}}

# N1
for kind in KINDS:
    for safe in (True, False):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(64, 4, generator=g)
        head = gp_head(GPReg, kind, in_features=4, num_inducing=16)
        head.init_inducing_(x, generator=g)
        proto_kernel = proto.kernel
        proto.kernel = lambda d2, k, s=safe: proto_kernel(d2, k, safe=s)
        try:
            xr = x.clone().requires_grad_(True)
            p = head(xr)
            loss = -head.log_prob(p, torch.randn(64, generator=g)).mean() + head._posterior_kl()
            loss.backward()
        finally:
            proto.kernel = proto_kernel
        grads = [xr.grad] + [q.grad for q in head.parameters() if q.grad is not None]
        finite = all(bool(torch.isfinite(t).all()) for t in grads)
        out["N1"][f"{kind} safe={safe}"] = finite
        print("N1", kind, "safe" if safe else "naive", "finite grads:", finite)

# N2
for kind in KINDS:
    for offset in (0.0, 1000.0):
        g = torch.Generator().manual_seed(1)
        x = torch.randn(2000, 8, generator=g, dtype=torch.float64) * 3 + offset
        head = gp_head(GPReg, kind, in_features=8, num_inducing=50).double()
        head.init_inducing_(x, generator=g)
        with torch.no_grad():
            head.inducing_loc.normal_(generator=g)
            ref = head(x)
            low = head.float()(x.float())
        err = {k: float((low[k].double() - ref[k]).abs().max()) for k in ("loc", "epistemic_scale")}
        out["N2"][f"{kind} offset={offset:g}"] = err
        print("N2", kind, f"offset {offset:6g}", {k: f"{v:.1e}" for k, v in err.items()})

# N3
for kind in KINDS:
    for D in (2, 8, 64):
        for M in (50, 200):
            g = torch.Generator().manual_seed(2)
            x = torch.randn(4000, D, generator=g, dtype=torch.float64)
            head = gp_head(GPReg, kind, in_features=D, num_inducing=M).double()
            head.init_inducing_(x, generator=g)
            z = head.inducing_points.detach()
            ell = float(head._lengthscale())
            for scale in (1.0, 4.0):  # the start, and a lengthscale trained 4x longer
                d2 = torch.cdist(z, z).pow(2) / (scale * ell) ** 2
                kzz = kernel(d2, kind)
                cond = float(torch.linalg.cond(kzz))
                k32 = kzz.float() + 1e-4 * torch.eye(M)
                ok = torch.linalg.cholesky_ex(k32).info.item() == 0
                key = f"{kind} D={D} M={M} ell x{scale:g}"
                out["N3"][key] = {"cond": cond, "float32_cholesky": ok}
                print("N3", f"{key:30s} cond {cond:8.1e} float32 cholesky ok: {ok}")

with open(sys.argv[1], "w") as fh:
    json.dump(out, fh, indent=1)
