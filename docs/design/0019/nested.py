"""Measurements of design 0019. ``python nested.py {vae,head,extra,classify} [--seeds N]``.

vae  : a VAE of MNIST digits, a code of d = 16 normal coordinates, a Bernoulli decoder
       whose first layer reads the nested prefixes (2, 4, 8, 16). Per size, the test
       negative ELBO, its reconstruction and KL terms, against a VAE trained with a code
       of that size alone, and against the VAE with d = 16 cut to m coordinates (the
       first m, or the m with the largest KL), the others at the prior mean.
       ``--only-alone`` runs the VAEs of one size only, to results/vae_alone.json.
extra: follow-ups of the VAE, ``--experiment``: ``weights`` (per-size weights of the
       losses), ``decoders`` (one whole decoder per size), ``long`` (more epochs, with
       the plain VAEs and their cuts). Results to results/vae_<experiment>.json.
head : heteroscedastic regression, y = sum_j w_j sin(x_j) + sigma(x) eps with decaying
       w_j over 32 inputs, an MLP backbone to d = 32 features, the nested projection
       before an IndependentNormal head, sizes (1, 2, 4, 8, 16, 32). Per size, the
       held-out NLL, the coverage of the central 50 % and 90 % intervals and the mean
       predictive stddev, against a model whose features have that size alone.
classify: the regime of [1], on MNIST digits: an MLP backbone to d = 64 features after a
       ReLU, kleros.layers.MatryoshkaLinear (sizes 2, ..., 64) before an
       IndependentCategorical head. Per size, the test accuracy and NLL, against a model
       whose features have that size alone, and against the plain model with d = 64
       whose first m features feed a new linear classifier trained on them, the
       backbone frozen (a linear probe). Results to results/classify.json, or to
       results/classify_<epochs>_epochs.json for another number of epochs than 20.
       ``--activation silu``: SiLU instead of the ReLU after the last layer, to
       results/classify_silu.json (or classify_<epochs>_epochs_silu.json).

Variants of the nested layer: ``separate`` (one weight and bias per size, MRL),
``tied`` (one weight, the first m columns, one shared bias, MRL-E) and ``tied_bias``
(one weight, one bias per size; not in [1], measured as a diagnostic of D4).
Results go to ``results/<name>.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch import Tensor, nn

import kleros

RESULTS = Path(__file__).parent / "results"
torch.set_num_threads(4)


class Nested(nn.Module):
    """Prototype of MatryoshkaLinear: [..., d] -> [..., g, out]."""

    def __init__(self, d: int, out: int, sizes: tuple[int, ...], variant: str) -> None:
        super().__init__()
        self.sizes, self.variant = sizes, variant
        if variant == "separate":
            self.weights = nn.ParameterList(
                [nn.Parameter(torch.empty(m, out).uniform_(-(m**-0.5), m**-0.5)) for m in sizes]
            )
            self.bias = nn.Parameter(
                torch.stack([torch.empty(out).uniform_(-(m**-0.5), m**-0.5) for m in sizes])
            )
        else:
            self.weight = nn.Parameter(torch.empty(d, out).uniform_(-(d**-0.5), d**-0.5))
            nb = len(sizes) if variant == "tied_bias" else 1
            self.bias = nn.Parameter(torch.empty(nb, out).uniform_(-(d**-0.5), d**-0.5))

    def forward(self, x: Tensor) -> Tensor:
        if self.variant == "separate":
            outs = [x[..., :m] @ w for m, w in zip(self.sizes, self.weights, strict=True)]
            return torch.stack(outs, -2) + self.bias
        starts = (0, *self.sizes[:-1])
        blocks = [x[..., a:b] @ self.weight[a:b] for a, b in zip(starts, self.sizes, strict=True)]
        return torch.stack(blocks, -2).cumsum(-2) + self.bias


class SeparateDecoders(nn.Module):
    """One whole decoder per size, as the classifiers of [1]: nothing shared after z."""

    def __init__(self, sizes: tuple[int, ...], hidden: int, out: int) -> None:
        super().__init__()
        self.sizes = sizes
        self.nets = nn.ModuleList(
            nn.Sequential(
                nn.Linear(m, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, out),
            )
            for m in sizes
        )

    def forward(self, z: Tensor) -> Tensor:
        return torch.stack(
            [net(z[..., :m]) for m, net in zip(self.sizes, self.nets, strict=True)], -2
        )


def first_layer(d: int, out: int, sizes: tuple[int, ...] | None, variant: str) -> nn.Module:
    return nn.Linear(d, out) if sizes is None else Nested(d, out, sizes, variant)


# --------------------------------------------------------------------------- vae


def mnist() -> tuple[Tensor, Tensor]:
    import torchvision

    root = Path.home() / ".cache" / "kleros"
    train = torchvision.datasets.MNIST(root, train=True, download=True)
    test = torchvision.datasets.MNIST(root, train=False, download=True)
    return train.data.flatten(1).float() / 255, test.data.flatten(1).float() / 255


def run_vae(
    d: int,
    sizes: tuple[int, ...] | None,
    variant: str,
    seed: int,
    data,
    epochs: int,
    cut: tuple[int, ...] = (),
    weights: tuple[float, ...] | None = None,
    decoders: str = "shared",
):
    x_train, x_test = data
    torch.manual_seed(seed)
    hidden = 256
    latent = kleros.layers.IndependentNormal(event_shape=d)
    encoder = nn.Sequential(
        nn.Linear(784, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, latent.input_size),
        latent,
    )
    pixels = kleros.layers.IndependentBernoulli(event_shape=784)
    if decoders == "separate":
        assert sizes is not None
        decoder = nn.Sequential(SeparateDecoders(sizes, hidden, pixels.input_size), pixels)
    else:
        decoder = nn.Sequential(
            first_layer(d, hidden, sizes, variant),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, pixels.input_size),
            pixels,
        )
    c = (
        None
        if weights is None
        else torch.tensor(weights, dtype=torch.float) / sum(weights) * len(weights)
    )
    params = [*encoder.parameters(), *decoder.parameters()]
    opt = torch.optim.Adam(params, lr=1e-3)
    g = 1 if sizes is None else len(sizes)
    idx = None if sizes is None else torch.tensor([m - 1 for m in sizes])

    def losses(x: Tensor) -> tuple[Tensor, Tensor]:
        q = encoder(x)
        prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
        z = latent.rsample(q)
        kl = latent.kl_divergence(q, prior)
        if sizes is None:
            return pixels.nll(decoder(z), x)[:, None], kl.sum(-1)[:, None]
        rec = pixels.nll(decoder(z), x[:, None].expand(-1, g, -1))
        return rec, kl.cumsum(-1)[:, idx]

    gen = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    for _ in range(epochs):
        perm = torch.randperm(len(x_train), generator=gen)
        for i in range(0, len(x_train), 128):
            x = torch.bernoulli(x_train[perm[i : i + 128]], generator=gen)
            rec, kl = losses(x)
            loss = (rec + kl).mean() if c is None else ((rec + kl) * c).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    seconds = time.perf_counter() - start
    with torch.no_grad():
        x = torch.bernoulli(x_test, generator=torch.Generator().manual_seed(123))
        recs, kls = zip(*(losses(x) for _ in range(4)), strict=True)
        rec, kl = torch.stack(recs).mean(0).mean(0), torch.stack(kls).mean(0).mean(0)
        out = {
            "neg_elbo": (rec + kl).tolist(),
            "rec": rec.tolist(),
            "kl": kl.tolist(),
            "seconds": seconds,
        }
        if sizes is None and cut:
            # a plain VAE cut to m coordinates: the m with the largest mean KL on the
            # training rows, the others at the prior mean 0. A valid ELBO of a model with
            # m latents whose decoder is the plain decoder.
            q = encoder(x_train[:10_000])
            prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
            order = latent.kl_divergence(q, prior).mean(0).argsort(descending=True)
            for name, keep_order in (("cut_first", torch.arange(d)), ("cut_top_kl", order)):
                recs, kls = [], []
                for m in cut:
                    keep = torch.zeros(d, dtype=torch.bool)
                    keep[keep_order[:m]] = True
                    r_m, k_m = [], []
                    for _ in range(4):
                        q = encoder(x)
                        prior = {
                            "loc": torch.zeros_like(q["loc"]),
                            "scale": torch.ones_like(q["scale"]),
                        }
                        z = latent.rsample(q) * keep
                        r_m.append(pixels.nll(decoder(z), x).mean())
                        k_m.append((latent.kl_divergence(q, prior) * keep).sum(-1).mean())
                    recs.append(float(torch.stack(r_m).mean()))
                    kls.append(float(torch.stack(k_m).mean()))
                out[name] = {
                    "neg_elbo": [a + b for a, b in zip(recs, kls, strict=True)],
                    "rec": recs,
                    "kl": kls,
                }
    return out


def vae(seeds: int, epochs: int, only_alone: bool = False) -> dict:
    data = mnist()
    d, sizes = 16, (2, 4, 8, 16)
    out: dict = {"d": d, "sizes": sizes, "epochs": epochs, "rows": len(data[0]), "runs": {}}
    for seed in range(seeds):
        for variant in () if only_alone else ("separate", "tied", "tied_bias"):
            r = run_vae(d, sizes, variant, seed, data, epochs)
            out["runs"].setdefault(variant, []).append(r)
            print(variant, seed, [round(v, 2) for v in r["neg_elbo"]], round(r["seconds"]))
        alone = {"neg_elbo": [], "rec": [], "kl": [], "seconds": 0.0}
        for m in sizes:
            r = run_vae(m, None, "", seed, data, epochs, cut=sizes if m == d else ())
            for name in ("cut_first", "cut_top_kl"):
                if name in r:
                    out["runs"].setdefault(name, []).append(r.pop(name))
            for k in ("neg_elbo", "rec", "kl"):
                alone[k].append(r[k][0])
            alone["seconds"] += r["seconds"]
        out["runs"].setdefault("alone", []).append(alone)
        print("alone", seed, [round(v, 2) for v in alone["neg_elbo"]])
    return out


def extra(
    experiment: str, seeds: int, epochs: int, weights: tuple[float, ...] | None = None
) -> dict:
    """Follow-up measurements of the cost of nesting (appendix C).

    weights  : per-size weights c of the negative ELBOs, normalised to mean 1.
    decoders : one whole decoder per size, nothing shared after z.
    long     : the nested VAE (c = 1) and the plain VAEs and their cuts, longer; with
               ``weights``, the nested VAE with those weights only.
    """
    data = mnist()
    d, sizes = 16, (2, 4, 8, 16)
    out: dict = {"d": d, "sizes": sizes, "epochs": epochs, "experiment": experiment, "runs": {}}
    configs: list[tuple[str, dict]] = []
    if experiment == "weights":
        configs = [
            ("c=1,1,1,2", {"weights": (1, 1, 1, 2)}),
            ("c=1,1,1,4", {"weights": (1, 1, 1, 4)}),
            ("c~m", {"weights": tuple(float(m) for m in sizes)}),
        ]
    elif experiment == "decoders":
        configs = [("separate decoders", {"decoders": "separate"})]
    else:
        configs = [("separate", {})] if weights is None else []
        if weights is not None:
            configs.append((f"c={','.join(str(w) for w in weights)}", {"weights": weights}))
    for seed in range(seeds):
        for name, kwargs in configs:
            r = run_vae(d, sizes, "separate", seed, data, epochs, **kwargs)
            out["runs"].setdefault(name, []).append(r)
            print(name, seed, [round(v, 2) for v in r["neg_elbo"]], round(r["seconds"]), flush=True)
        if experiment == "long" and weights is None:
            alone = {"neg_elbo": [], "rec": [], "kl": [], "seconds": 0.0}
            for m in sizes:
                r = run_vae(m, None, "", seed, data, epochs, cut=sizes if m == d else ())
                for name in ("cut_first", "cut_top_kl"):
                    if name in r:
                        out["runs"].setdefault(name, []).append(r.pop(name))
                for k in ("neg_elbo", "rec", "kl"):
                    alone[k].append(r[k][0])
                alone["seconds"] += r["seconds"]
            out["runs"].setdefault("alone", []).append(alone)
            print("alone", seed, [round(v, 2) for v in alone["neg_elbo"]], flush=True)
    return out


# --------------------------------------------------------------------------- head


def regression(n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
    x = torch.randn(n, 32, generator=gen)
    w = torch.arange(1, 33).float() ** -0.75
    f = (torch.sin(1.5 * x) * w).sum(-1)
    sigma = 0.1 + 0.4 * torch.sigmoid(2 * x[:, 0]) + 0.2 * x[:, 1].abs()
    return x, (f + sigma * torch.randn(n, generator=gen))[:, None]


def run_head(d: int, sizes: tuple[int, ...] | None, variant: str, seed: int, steps: int):
    gen = torch.Generator().manual_seed(1000 + seed)
    x_train, y_train = regression(20_000, gen)
    x_test, y_test = regression(10_000, gen)
    torch.manual_seed(seed)
    head = kleros.layers.IndependentNormal(event_shape=1)
    head.estimate_target_stats_(y_train)
    backbone = nn.Sequential(
        nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, d)
    )
    model = nn.Sequential(backbone, first_layer(d, head.input_size, sizes, variant), head)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = 1 if sizes is None else len(sizes)
    loss_fn = kleros.losses.NLLLoss(head)
    for _ in range(steps):
        i = torch.randint(len(x_train), (256,), generator=gen)
        y = y_train[i] if sizes is None else y_train[i][:, None].expand(-1, g, 1)
        loss = loss_fn(model(x_train[i]), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = model(x_test)
        y = y_test if sizes is None else y_test[:, None].expand(-1, g, 1)
        nll = head.nll(p, y).mean(0)
        u = torch.special.ndtr((y - p["loc"]) / p["scale"])
        cov50 = ((u > 0.25) & (u < 0.75)).float().mean(0).flatten()
        cov90 = ((u > 0.05) & (u < 0.95)).float().mean(0).flatten()
        std = head.stddev(p).mean(0).flatten()
    return {
        k: v.reshape(-1).tolist()
        for k, v in {"nll": nll, "cov50": cov50, "cov90": cov90, "stddev": std}.items()
    }


def heads(seeds: int, steps: int) -> dict:
    d, sizes = 32, (1, 2, 4, 8, 16, 32)
    out: dict = {"d": d, "sizes": sizes, "steps": steps, "rows": 20_000, "runs": {}}
    for seed in range(seeds):
        for variant in ("separate", "tied", "tied_bias"):
            r = run_head(d, sizes, variant, seed, steps)
            out["runs"].setdefault(variant, []).append(r)
            print(variant, seed, [round(v, 3) for v in r["nll"]])
        alone: dict = {"nll": [], "cov50": [], "cov90": [], "stddev": []}
        for m in sizes:
            r = run_head(m, None, "", seed, steps)
            for k in alone:
                alone[k].append(r[k][0])
        out["runs"].setdefault("alone", []).append(alone)
        print("alone", seed, [round(v, 3) for v in alone["nll"]])
    return out


# --------------------------------------------------------------------------- classify


def mnist_labels() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    import torchvision

    root = Path.home() / ".cache" / "kleros"
    train = torchvision.datasets.MNIST(root, train=True, download=True)
    test = torchvision.datasets.MNIST(root, train=False, download=True)
    return (
        train.data.flatten(1).float() / 255,
        train.targets,
        test.data.flatten(1).float() / 255,
        test.targets,
    )


def run_classify(
    d: int,
    sizes: tuple[int, ...] | None,
    seed: int,
    data,
    epochs: int,
    probe=(),
    activation: str = "relu",
):
    x_train, y_train, x_test, y_test = data
    torch.manual_seed(seed)
    head = kleros.layers.IndependentCategorical(num_categories=10)
    backbone = nn.Sequential(
        nn.Linear(784, 256),
        nn.SiLU(),
        nn.Linear(256, 256),
        nn.SiLU(),
        nn.Linear(256, d),
        nn.ReLU() if activation == "relu" else nn.SiLU(),
    )
    proj = (
        nn.Linear(d, head.input_size)
        if sizes is None
        else kleros.layers.MatryoshkaLinear(
            in_features=d, out_features=head.input_size, nested_sizes=sizes
        )
    )
    model = nn.Sequential(backbone, proj, head)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = kleros.losses.NLLLoss(head)
    g = 1 if sizes is None else len(sizes)

    def target(y: Tensor) -> Tensor:
        return y if sizes is None else y[:, None].expand(-1, g)

    gen = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    for _ in range(epochs):
        perm = torch.randperm(len(x_train), generator=gen)
        for i in range(0, len(x_train), 128):
            j = perm[i : i + 128]
            loss = loss_fn(model(x_train[j]), target(y_train[j]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    seconds = time.perf_counter() - start

    def scores(params: dict, y: Tensor) -> tuple[list[float], list[float]]:
        nll = head.nll(params, y).mean(0).reshape(-1)
        acc = (params["logits"].argmax(-1) == y).float().mean(0).reshape(-1)
        return acc.tolist(), nll.tolist()

    model.eval()
    with torch.no_grad():
        acc, nll = scores(model(x_test), target(y_test))
    out: dict = {"acc": acc, "nll": nll, "seconds": seconds}
    if probe:
        # the plain model cut to its first m features, a new linear classifier fit on
        # them with the backbone frozen. The features of a plain model are exchangeable,
        # so the first m are as good as any m chosen without looking at them.
        with torch.no_grad():
            f_train, f_test = backbone(x_train), backbone(x_test)
        accs, nlls = [], []
        for m in probe:
            torch.manual_seed(seed)
            lin = nn.Linear(m, head.input_size)
            opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
            for _ in range(10):
                perm = torch.randperm(len(f_train), generator=gen)
                for i in range(0, len(f_train), 512):
                    j = perm[i : i + 512]
                    loss = loss_fn(head(lin(f_train[j, :m])), y_train[j])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                a, n = scores(head(lin(f_test[:, :m])), y_test)
            accs.append(a[0])
            nlls.append(n[0])
        out["probe"] = {"acc": accs, "nll": nlls}
    return out


def classify(seeds: int, epochs: int, activation: str = "relu") -> dict:
    data = mnist_labels()
    d, sizes = 64, (2, 4, 8, 16, 32, 64)
    out: dict = {
        "d": d,
        "sizes": sizes,
        "epochs": epochs,
        "activation": activation,
        "rows": len(data[0]),
        "runs": {},
    }
    for seed in range(seeds):
        r = run_classify(d, sizes, seed, data, epochs, activation=activation)
        out["runs"].setdefault("nested", []).append(r)
        print("nested", seed, [round(v, 4) for v in r["acc"]], round(r["seconds"]), flush=True)
        alone: dict = {"acc": [], "nll": [], "seconds": 0.0}
        for m in sizes:
            probe = sizes[:-1] if m == d else ()
            r = run_classify(m, None, seed, data, epochs, probe, activation)
            if "probe" in r:
                probe = r.pop("probe")
                probe["acc"].append(r["acc"][0])
                probe["nll"].append(r["nll"][0])
                out["runs"].setdefault("cut_probe", []).append(probe)
            alone["acc"].append(r["acc"][0])
            alone["nll"].append(r["nll"][0])
            alone["seconds"] += r["seconds"]
        out["runs"].setdefault("alone", []).append(alone)
        print("alone", seed, [round(v, 4) for v in alone["acc"]], flush=True)
        print("cut_probe", seed, [round(v, 4) for v in out["runs"]["cut_probe"][-1]["acc"]])
    return out


def summarise(out: dict) -> None:
    for variant, runs in out["runs"].items():
        for key in runs[0]:
            if key == "seconds":
                continue
            cols = list(zip(*(r[key] for r in runs), strict=True))
            mean = [statistics.fmean(c) for c in cols]
            sd = [statistics.stdev(c) if len(c) > 1 else math.nan for c in cols]
            out.setdefault("summary", {}).setdefault(variant, {})[key] = {"mean": mean, "sd": sd}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["vae", "head", "extra", "classify"])
    parser.add_argument("--experiment", choices=["weights", "decoders", "long"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--weights", type=float, nargs="+", help="extra long: per-size weights")
    parser.add_argument("--only-alone", action="store_true", help="vae: skip the nested runs")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument(
        "--activation", choices=["relu", "silu"], default="relu", help="classify: last layer"
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.name == "extra":
        weights = None if args.weights is None else tuple(args.weights)
        out = extra(args.experiment, args.seeds, args.epochs, weights)
        summarise(out)
        RESULTS.mkdir(exist_ok=True)
        suffix = "" if weights is None else "_weighted"
        (RESULTS / f"vae_{args.experiment}{suffix}.json").write_text(json.dumps(out, indent=1))
        return
    if args.name == "vae":
        out = vae(args.seeds, args.epochs, args.only_alone)
    elif args.name == "classify":
        out = classify(args.seeds, args.epochs, args.activation)
    else:
        out = heads(args.seeds, args.steps)
    summarise(out)
    RESULTS.mkdir(exist_ok=True)
    name = "vae_alone" if args.name == "vae" and args.only_alone else args.name
    if args.name == "classify" and args.epochs != 20:
        name = f"classify_{args.epochs}_epochs"
    if args.name == "classify" and args.activation != "relu":
        name += f"_{args.activation}"
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
