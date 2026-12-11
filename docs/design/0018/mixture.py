"""Measurements of design 0018. ``python mixture.py {cost,value} [--seeds N]``.

cost  : the marginal mixture of k members as served: ONNX graph size, export time and
        latency of mean, stddev and three quantiles (bisection) for k = 2, 8, 32. The
        mixture heads of kleros with k components are exactly the marginals of a mixture
        of k Normal / MultivariateNormal* members (IndependentMixtureNormal) and of k
        StudentT / MultivariateStudentT* members (IndependentMixtureStudentT).
value : TabM with MultivariateNormalTriL members (E = 2), trained on the mean of the
        member losses, on data with a gap. The mixture of the members against one member:
        joint NLL, 90 % marginal coverage, and the epistemic spread in the gap.

Results go to ``results/<name>.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

import torch
from torch import nn

import kleros

RESULTS = Path(__file__).parent / "results"
LEVELS = (0.05, 0.5, 0.95)


# ---------------------------------------------------------------------------- the mixture


def marginal_mixture(member: kleros.layers.DistributionHead, p: dict[str, torch.Tensor]):
    """Return the marginal mixture of members ``p`` (member dim -2 of loc) as params.

    For Normal or MultivariateNormal* members the marginal of element i of member j is
    N(loc_ji, sigma_ji), sigma the member's marginal stddev; the mixture of k of them is an
    IndependentMixtureNormal with k equal weights.
    """
    loc = member.mean(p)  # [B, k, E]
    scale = member.stddev(p)
    loc, scale = loc.transpose(-1, -2), scale.transpose(-1, -2)  # [B, E, k]
    return {"logits": torch.zeros_like(loc), "loc": loc, "scale": scale}


def mixture_log_prob(member, p, y: torch.Tensor) -> torch.Tensor:
    """Joint log density of the mixture: logsumexp over members, minus log k."""
    k = p["loc"].shape[-2]
    yk = y[:, None].expand(-1, k, -1)
    return torch.logsumexp(member.log_prob(p, yk), -1) - math.log(k)


# ---------------------------------------------------------------------------- cost


def _latency(fn, repeats: int = 30) -> float:
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(times)


def cost(_: argparse.Namespace) -> list[dict[str, object]]:
    """Export the marginal views and time them at batch 1024."""
    import onnx
    import onnxruntime as ort

    rows = []
    for family in ("normal", "student_t"):
        for e in (1, 8):
            for k in (2, 8, 32):
                torch.manual_seed(0)
                if family == "normal":
                    head = kleros.layers.IndependentMixtureNormal(event_shape=e, num_components=k)
                else:
                    head = kleros.layers.IndependentMixtureStudentT(
                        event_shape=e, num_components=k, df=4.0
                    )
                model = nn.Sequential(nn.Linear(4, head.input_size), head).eval()
                x = torch.randn(1024, 4)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "m.onnx"
                    t0 = time.perf_counter()
                    kleros.serving.export_onnx(
                        model,
                        torch.randn(8, 4),
                        path,
                        summaries=("mean", "stddev"),
                        quantiles=LEVELS,
                    )
                    export_s = time.perf_counter() - t0
                    nodes = len(onnx.load(str(path)).graph.node)
                    sess = ort.InferenceSession(str(path))
                    onnx_ms = _latency(lambda sess=sess, x=x: sess.run(None, {"x": x.numpy()}))

                def eager(
                    model: nn.Module = model, head: nn.Module = head, x: torch.Tensor = x
                ) -> None:
                    with torch.no_grad():
                        p = model(x)
                        head.mean(p), head.stddev(p), head.quantiles(p, LEVELS)

                row = {
                    "family": family,
                    "E": e,
                    "k": k,
                    "nodes": nodes,
                    "export_s": round(export_s, 1),
                    "onnx_ms": round(onnx_ms, 2),
                    "eager_ms": round(_latency(eager), 2),
                }
                print(row, flush=True)
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------- value


def gap_data(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return x in [-3, 3] and y in R^2 with correlated, heteroscedastic noise around two curves."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=g) * 6 - 3
    f = torch.cat([torch.sin(1.5 * x), 0.5 * x * torch.cos(x)], -1)
    s = 0.1 + 0.1 * (x + 3) / 6
    z1, z2 = torch.randn(n, 1, generator=g), torch.randn(n, 1, generator=g)
    noise = torch.cat([z1, 0.6 * z1 + 0.8 * z2], -1) * s
    return x, f + noise


def in_gap(x: torch.Tensor) -> torch.Tensor:
    """Return the rows whose x lies in the interval left out of training."""
    return (x[:, 0] > -0.5) & (x[:, 0] < 1.0)


def value(args: argparse.Namespace) -> list[dict[str, object]]:
    """Train TabM with MultivariateNormalTriL; compare the mixture with the members."""
    rows = []
    for k in (8, 32):
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            x, y = gap_data(6000, seed)
            train = ~in_gap(x)
            x_tr, y_tr = x[train][:4000], y[train][:4000]
            x_te, y_te = gap_data(4000, 1000 + seed)
            head = kleros.layers.MultivariateNormalTriL(event_shape=2)
            head.estimate_target_stats_(y_tr)
            backbone = kleros.layers.TabMBackbone(
                in_features=1, ensemble_size=k, num_layers=2, hidden_size=128, dropout=0.0
            )
            proj = kleros.layers.LinearEnsemble(
                in_features=128, out_features=head.input_size, ensemble_size=k
            )
            model = nn.Sequential(backbone, proj, head)
            loss_fn = kleros.losses.NLLLoss(head)
            opt = torch.optim.Adam(model.parameters(), lr=2e-3)
            g = torch.Generator().manual_seed(seed)
            t0 = time.perf_counter()
            for _ in range(args.steps):
                idx = torch.randint(0, len(x_tr), (256,), generator=g)
                yk = y_tr[idx][:, None].expand(-1, k, -1)
                opt.zero_grad()
                loss_fn(model(x_tr[idx]), yk).backward()  # the mean of the member losses
                opt.step()
            model.eval()
            with torch.no_grad():
                p = model(x_te)
                mix = marginal_mixture(head, p)
                mhead = kleros.layers.IndependentMixtureNormal(event_shape=2, num_components=k)
                q_mix = mhead.quantiles(mix, (0.05, 0.95))
                q_one = head.quantiles({n: v[:, 0] for n, v in p.items()}, (0.05, 0.95))
                lp_mix = mixture_log_prob(head, p, y_te)
                lp_members = head.log_prob(p, y_te[:, None].expand(-1, k, -1))  # [B, k]
                member_sd = head.stddev(p)  # [B, k, E]
                noise = member_sd.pow(2).mean(1).sqrt()
                epistemic = head.mean(p).std(1, unbiased=False)
            gap = in_gap(x_te)
            row: dict[str, object] = {"k": k, "seed": seed, "train_s": time.perf_counter() - t0}
            for name, sel in (("dense", ~gap), ("gap", gap)):
                yy = y_te[sel]

                def cover(q: torch.Tensor, sel=sel, yy=yy) -> float:
                    q = q[sel]
                    return float(((yy >= q[..., 0]) & (yy <= q[..., 1])).double().mean())

                row[f"{name}_nll_mixture"] = float(-lp_mix[sel].mean())
                row[f"{name}_nll_member_mean"] = float(-lp_members[sel].mean())
                row[f"{name}_nll_member0"] = float(-lp_members[sel][:, 0].mean())
                row[f"{name}_cover90_mixture"] = cover(q_mix)
                row[f"{name}_cover90_member0"] = cover(q_one)
                row[f"{name}_epistemic_over_noise"] = float((epistemic[sel] / noise[sel]).mean())
            print(
                {a: round(b, 3) if isinstance(b, float) else b for a, b in row.items()}, flush=True
            )
            rows.append(row)
    return rows


def main() -> None:
    """Run one experiment and write its results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("cost", "value"))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = {"cost": cost, "value": value}[args.name](args)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.name}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
