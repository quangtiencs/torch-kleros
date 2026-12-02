"""P1–P4 — numerics and cost of the sparse GP head, design 0006."""

import json
import math
import time

import torch

from sgp import SparseGP, meanfield_logits

torch.set_num_threads(2)


def fitted_gp(M=50, D=128, N=2000, seed=0, offset=0.0):
    """GP with Titsias' optimal q for a regression problem, in float64."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(N, D, generator=g, dtype=torch.float64) + offset
    y = torch.sin(X[:, :3].sum(1))
    gp = SparseGP(D, 1, M, jitter=1e-6).double()
    with torch.no_grad():
        gp.Z.copy_(X[torch.randperm(N, generator=g)[:M]])
        ls = torch.pdist(X[:500]).mean().item() / 2
        gp.raw_ls.fill_(math.log(math.expm1(ls)))
        Linv = gp._Linv()[0]
        Kxz = gp._kernel(X, gp.Z, gp.lengthscale(), gp.outputscale())[0]
        A = Kxz @ Linv.T
        s2 = 0.1**2
        S = torch.linalg.inv(torch.eye(M, dtype=torch.float64) + A.T @ A / s2)
        m = S @ A.T @ y / s2
        LS = torch.linalg.cholesky(S)
        gp.m.copy_(m[None])
        gp.raw_LS.copy_(torch.tril(LS, -1)[None])
        gp.raw_LS_diag.copy_(torch.log(torch.expm1(torch.diagonal(LS).clamp_min(2e-6) - 1e-6))[None])
    return gp, X, g


def p1_p2():
    out = []
    for offset in (0.0, 100.0):
        gp, X, g = fitted_gp(offset=offset)
        pts = {
            "at Z": gp.Z.detach().clone(),
            "data": X[:2000],
            "near": X[:2000] + 0.3 * torch.randn(2000, X.shape[1], generator=g, dtype=torch.float64),
            "far": X[:2000] + 5 * torch.randn(2000, X.shape[1], generator=g, dtype=torch.float64),
        }
        for name, x in pts.items():
            with torch.no_grad():
                m64, v64, s064 = gp(x)
                sc64 = (v64 / s064).clamp(0, 1)
                g32 = SparseGP(gp.Z.shape[1], 1, gp.M).float()
                g32.load_state_dict({k: v.float() for k, v in gp.state_dict().items()})
                m32, v32, s032 = g32(x.float(), chol_dtype=torch.float64)  # design path
                sc32 = (v32 / s032).clamp(0, 1)
                g32.jitter = 1e-4
                m32b, v32b, s032b = g32(x.float(), chol_dtype=torch.float32)  # MPS path
                sc32b = (v32b / s032b).clamp(0, 1)
            err = lambda a, b: (a.double() - b).abs().max().item()
            out.append(dict(
                offset=offset, points=name, score64_median=sc64.median().item(),
                f32_mean_err=err(m32, m64), f32_score_err=err(sc32, sc64),
                f32chol_mean_err=err(m32b, m64), f32chol_score_err=err(sc32b, sc64),
                f32_epi_rel_err=((v32.double().sqrt() - v64.sqrt()).abs() / v64.sqrt().clamp_min(1e-12)).median().item(),
            ))
    return out


def p2_mps():
    if not torch.backends.mps.is_available():
        return "no mps"
    try:
        A = torch.randn(50, 50, device="mps")
        L = torch.linalg.cholesky(A @ A.T + 50 * torch.eye(50, device="mps"))
        ok_chol = bool(torch.isfinite(L).all().item())
    except Exception as e:  # noqa: BLE001
        ok_chol = f"error: {type(e).__name__}: {str(e)[:80]}"
    try:
        torch.zeros(2, device="mps", dtype=torch.float64)
        ok64 = True
    except Exception as e:  # noqa: BLE001
        ok64 = f"error: {type(e).__name__}"
    try:
        L = torch.linalg.cholesky(torch.eye(4, device="mps"))
        Li = torch.linalg.solve_triangular(L, torch.eye(4, device="mps"), upper=False)
        ok_tri = bool(torch.isfinite(Li).all().item())
    except Exception as e:  # noqa: BLE001
        ok_tri = f"error: {type(e).__name__}: {str(e)[:80]}"
    return dict(cholesky_f32=ok_chol, float64=ok64, solve_triangular_f32=ok_tri)


def p3():
    out = []
    B = 256
    for D in (128, 640):
        for M in (10, 50, 200, 500):
            gp = SparseGP(D, 10, M)
            x = torch.randn(B, D, requires_grad=True)
            for form in ("direct", "expanded"):
                def kern(a, b, ls, os, form=form):
                    if form == "direct":
                        d2 = ((a.unsqueeze(-2) - b.unsqueeze(-3)) ** 2).sum(-1)
                    else:
                        d2 = (a**2).sum(-1)[..., :, None] - 2 * a @ b.transpose(-1, -2) + (b**2).sum(-1)[..., None, :]
                        d2 = d2.clamp_min(0)
                    return os[..., None, None] * torch.exp(-0.5 * d2 / ls[..., None, None] ** 2)
                gp._kernel = kern
                for _ in range(2):
                    mean, var, _ = gp(x)
                    (mean.sum() + var.sum() + gp.kl()).backward()
                t = time.perf_counter()
                reps = 10
                for _ in range(reps):
                    mean, var, _ = gp(x)
                    (mean.sum() + var.sum() + gp.kl()).backward()
                ms = (time.perf_counter() - t) / reps * 1e3
                out.append(dict(D=D, M=M, form=form, ms=round(ms, 2),
                                diff_MiB=round(B * M * D * 4 / 2**20, 1) if form == "direct" else 0))
    return out


def p4():
    out = []
    g = torch.Generator().manual_seed(0)
    for K in (2, 10, 100):
        for v in (0.01, 0.1, 1.0, 10.0):
            mu = 3 * torch.randn(2000, K, generator=g, dtype=torch.float64)
            var = torch.full((2000, K), v, dtype=torch.float64)
            eps = torch.randn(4000, 2000, K, generator=g, dtype=torch.float64)
            p_mc = torch.softmax(mu + var.sqrt() * eps, -1).mean(0)
            lmf = torch.log_softmax(meanfield_logits(mu, var), -1)
            kl = (p_mc * (torch.log(p_mc.clamp_min(1e-300)) - lmf)).sum(-1).mean().item()
            ent_mc = -(p_mc * torch.log(p_mc.clamp_min(1e-300))).sum(-1)
            pmf = lmf.exp()
            ent_mf = -(pmf * lmf).sum(-1)
            out.append(dict(K=K, v=v, kl_mc_mf=kl, entropy_abs_err=(ent_mc - ent_mf).abs().mean().item()))
    return out


if __name__ == "__main__":
    res = {"P1": p1_p2(), "P2_mps": p2_mps(), "P3": p3(), "P4": p4()}
    json.dump(res, open("p.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
