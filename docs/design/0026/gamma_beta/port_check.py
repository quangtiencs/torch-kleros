"""Check the library port of the three CRPS forms against the prototypes and references.

Run: python port_check.py

1. Port against prototype on the prototype grids, float32 and float64: largest absolute
   difference of the score and of its gradients (0 means bit-for-bit).
2. R: the port in float64 against the mpmath references, a subset of rows.
3. P: the port in float32 against the port in float64, worst per regime, with the
   counts of negative and non-finite values; and non-finite gradients.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F_

import beta as B
import kleros
import weibull as W
from common import F32, F64, fmt, rel_err

WEIBULL = kleros.layers.IndependentWeibull()
BETA = kleros.layers.IndependentBeta()
ZOIB = kleros.layers.IndependentZeroOneInflatedBeta()


def port_weibull(s, k, y):
    return WEIBULL.crps({"scale": s, "concentration": k}, y)


def port_beta(mu, phi, y):
    return BETA.crps({"proportion": mu, "concentration": phi}, y)


def port_zoib(logits, mu, phi, y):
    return ZOIB.crps({"gate_logits": logits, "proportion": mu, "concentration": phi}, y)


def diff(fn_port, fn_proto, inputs, dt):
    """Largest |port - proto| of the value and of every gradient."""
    a = [x.to(dt).clone().requires_grad_() for x in inputs]
    b = [x.to(dt).clone().requires_grad_() for x in inputs]
    va, vb = fn_port(*a), fn_proto(*b)
    ga = torch.autograd.grad(va.sum(), a, allow_unused=True)
    gb = torch.autograd.grad(vb.sum(), b, allow_unused=True)
    dv = float((va - vb).abs().max())
    dg = max(float((x - z).abs().nan_to_num(0).max()) for x, z in zip(ga, gb))
    same_nan = all(bool((torch.isfinite(x) == torch.isfinite(z)).all()) for x, z in zip(ga, gb))
    return dv, dg, same_nan


def zoib_rows(mu0, phi0, kind, seed, gate):
    mu, phi, y = B.make_rows(mu0, phi0, kind, seed, rows=60)
    logits = torch.log(torch.tensor(gate, dtype=F64)).expand(len(y), 3).float()
    return logits, mu, phi, y


def part1():
    print("1. port against prototype: largest |difference| of value, of gradients")
    print("| head | dtype | value | gradients | same non-finite pattern |")
    print("|---|---|---|---|---|")
    for dt in (F32, F64):
        dv = dg = 0.0
        ok = True
        for k0 in W.K_LIST:
            for j, kind in enumerate(W.KINDS):
                rows = W.make_rows(k0, kind, 77 + j, rows=60)
                v, g, s = diff(port_weibull, W.crps_weibull, rows, dt)
                dv, dg, ok = max(dv, v), max(dg, g), ok and s
        print(f"| IndependentWeibull | {dt} | {fmt(dv)} | {fmt(dg)} | {ok} |")
        dv = dg = 0.0
        ok = True
        for phi0 in B.PHI_LIST:
            for mi, mu0 in enumerate(B.MU_LIST):
                for j, kind in enumerate(B.KINDS):
                    rows = B.make_rows(mu0, phi0, kind, 300 + 10 * mi + j, rows=60)
                    v, g, s = diff(port_beta, B.crps_beta, rows, dt)
                    dv, dg, ok = max(dv, v), max(dg, g), ok and s
        print(f"| IndependentBeta | {dt} | {fmt(dv)} | {fmt(dg)} | {ok} |")
        dv = dg = 0.0
        ok = True
        for gate in B.GATES.values():
            for phi0 in B.Z_PHI:
                for mi, mu0 in enumerate((0.5, 0.1, 1e-3)):
                    for j, kind in enumerate(B.KINDS):
                        rows = zoib_rows(mu0, phi0, kind, 500 + 10 * mi + j, gate)
                        v, g, s = diff(port_zoib, B.crps_zoib, rows, dt)
                        dv, dg, ok = max(dv, v), max(dg, g), ok and s
        print(f"| IndependentZeroOneInflatedBeta | {dt} | {fmt(dv)} | {fmt(dg)} | {ok} |")
    print()


def part2():
    print("2. R: the port in float64 against mpmath (largest relative error)")
    print("| head | rows | error |")
    print("|---|---|---|")
    worst, n = 0.0, 0
    for k0 in W.K_LIST:
        for j, kind in enumerate(W.KINDS):
            s, k, y = W.make_rows(k0, kind, 900 + j, rows=3)
            got = port_weibull(s.double(), k.double(), y.double())
            for i in range(3):
                ref = W.ref_published_mp(s[i].item(), k[i].item(), y[i].item())
                worst, n = max(worst, abs(got[i].item() - ref) / abs(ref)), n + 1
    print(f"| IndependentWeibull | {n} | {fmt(worst)} |")
    for lo, hi, label in ((0, 6, "phi <= 1e3"), (6, 9, "phi >= 1e4")):
        worst, n = 0.0, 0
        for phi0 in B.PHI_LIST[lo:hi]:
            for mi, mu0 in enumerate(B.MU_LIST):
                for j, kind in enumerate(B.KINDS):
                    mu, phi, y = B.make_rows(mu0, phi0, kind, 950 + 10 * mi + j, rows=2)
                    got = port_beta(mu.double(), phi.double(), y.double())
                    for i in range(2):
                        ref = float(B.ref_beta_mp(mu[i].item(), phi[i].item(), y[i].item()))
                        worst, n = max(worst, abs(got[i].item() - ref) / abs(ref)), n + 1
        print(f"| IndependentBeta, {label} | {n} | {fmt(worst)} |")
    for lo, hi, label in ((0, 3, "phi <= 1e3"), (3, 4, "phi = 1e6")):
        worst, n = 0.0, 0
        for gate in B.GATES.values():
            for phi0 in B.Z_PHI[lo:hi]:
                for j, kind in enumerate(B.KINDS):
                    logits, mu, phi, y = zoib_rows(0.1, phi0, kind, 990 + j, gate)
                    got = port_zoib(logits.double(), mu.double(), phi.double(), y.double())
                    for i in range(2):
                        p = F_.softmax(logits[i].double(), -1)
                        ref = float(
                            B.ref_zoib_mp(tuple(p.tolist()), mu[i].item(), phi[i].item(), y[i].item())
                        )
                        worst, n = max(worst, abs(got[i].item() - ref) / abs(ref)), n + 1
        print(f"| IndependentZeroOneInflatedBeta, {label} | {n} | {fmt(worst)} |")
    print()


def part3():
    print("3. P: the port in float32 against float64, relative to max(score, 1e-3 sd)")
    print("| head | regime | error | negative / non-finite | non-finite gradients |")
    print("|---|---|---|---|---|")

    def check(fn, rows, floor):
        r64 = fn(*[x.double() for x in rows])
        xs = [x.clone().requires_grad_() for x in rows]
        r32 = fn(*xs)
        grads = torch.autograd.grad(r32.sum(), xs)
        e = float(rel_err(r32, r64, floor).max())
        neg = int((r32 < 0).sum())
        nf = int((~torch.isfinite(r32)).sum())
        nfg = sum(int((~torch.isfinite(g)).sum()) for g in grads)
        return e, neg, nf, nfg

    for k0 in W.K_LIST:
        for j, kind in enumerate(W.KINDS):
            s, k, y = W.make_rows(k0, kind, 1000 * j + int(k0 * 7) % 997)
            _, sd = W.sd_mean(k.double().numpy())
            floor = 1e-3 * s.double() * torch.tensor(sd)
            e, neg, nf, nfg = check(port_weibull, (s, k, y), floor)
            print(f"| Weibull | k={k0:g}, {kind} | {fmt(e)} | {neg} / {nf} | {nfg} |")
    for phi0 in B.PHI_LIST:
        for j, kind in enumerate(B.KINDS):
            e_all, counts = 0.0, [0, 0, 0]
            for mi, mu0 in enumerate(B.MU_LIST):
                mu, phi, y = B.make_rows(mu0, phi0, kind, 5000 + 100 * mi + j + int(math.log10(phi0) * 7))
                e, neg, nf, nfg = check(port_beta, (mu, phi, y), 1e-3 * B.sd_of(mu, phi))
                e_all = max(e_all, e)
                counts = [counts[0] + neg, counts[1] + nf, counts[2] + nfg]
            print(f"| Beta | phi={phi0:g}, {kind} | {fmt(e_all)} | {counts[0]} / {counts[1]} | {counts[2]} |")
    for name, gate in B.GATES.items():
        for phi0 in B.Z_PHI:
            e_all, counts = 0.0, [0, 0, 0]
            for mi, mu0 in enumerate((0.5, 0.1, 1e-3)):
                for j, kind in enumerate(B.KINDS):
                    logits, mu, phi, y = zoib_rows(mu0, phi0, kind, 7000 + 10 * mi + j, gate)
                    pr = torch.tensor(gate, dtype=F64)
                    m = pr[2] + pr[1] * mu.double()
                    v = pr[1] * mu.double() * (1 - mu.double()) / (1 + phi.double())
                    var = pr[0] * m**2 + pr[2] * (1 - m) ** 2 + pr[1] * (v + (mu.double() - m) ** 2)
                    e, neg, nf, nfg = check(port_zoib, (logits, mu, phi, y), 1e-3 * var.sqrt())
                    e_all = max(e_all, e)
                    counts = [counts[0] + neg, counts[1] + nf, counts[2] + nfg]
            print(f"| ZOIB | {name}, phi={phi0:g} | {fmt(e_all)} | {counts[0]} / {counts[1]} | {counts[2]} |")


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    part1()
    part2()
    part3()
