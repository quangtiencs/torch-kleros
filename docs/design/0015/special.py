"""Design 0015 prototype: what the excess loss of the head benchmark does not show.

Weight decay pulls every parameter it reaches towards 0, also those that kleros layers own:
a posterior's scale, inducing points, cutpoints, a learned ``df``. These tasks train
longer than the benchmark (5000 steps) and measure those quantities directly, with every
configuration of ``optimizers.py`` at the learning rate its sweep chose.

Tasks
-----
vll        VariationalRegressionNormal on y = sin(3x) + 0.2 eps, x in [-2, 2]: test NLL,
           noise_stddev (true 0.2), epistemic_stddev at x = 0 and at x = 4 (no data)
bnn        BayesianLinear network with IndependentNormal, same data: test NLL of the
           Monte Carlo predictive, spread of the mean at x = 0 and at x = 4
sgp        SparseGPRegressionNormal, same data: test NLL, noise_stddev, AUROC of
           ood_score between x in [-2, 2] and |x| in [3, 6]
student_t  IndependentStudentTLearnedDf, y = sin(3x) + 0.3 t_5: test NLL, learned df
ordinal    IndependentOrdinalLogistic, 5 classes, eta = 2 sin(3x) plus logistic noise,
           cutpoints -2, -0.7, 0.7, 2: test NLL, largest error of the cutpoint gaps
           (the gaps are identified; a common shift is not)

Usage, from the repository root::

    python docs/design/0015/special.py run --jobs 6
    python docs/design/0015/special.py report
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import statistics
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import optimizers as opt  # noqa: E402

import kleros  # noqa: E402

L = kleros.layers
TASKS = ("vll", "bnn", "sgp", "student_t", "ordinal")
SEEDS = (0, 1, 2, 3, 4)
STEPS, BATCH, N_TRAIN, N_TEST = 5000, 256, 4000, 4000
TRUE_CUTS = torch.tensor([-2.0, -0.7, 0.7, 2.0])


def _data(task: str, n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1, generator=g) * 4 - 2
    f = torch.sin(3 * x)
    if task in ("vll", "bnn", "sgp"):
        return x, f + 0.2 * torch.randn(n, 1, generator=g)
    if task == "student_t":
        z = torch.randn(n, 1, generator=g)
        chi2 = torch.distributions.Chi2(5.0).sample((n, 1))
        return x, f + 0.3 * z / torch.sqrt(chi2 / 5)
    u = torch.rand(n, 1, generator=g).clamp(1e-6, 1 - 1e-6)
    latent = 2 * f + torch.log(u / (1 - u))
    return x, (latent > TRUE_CUTS).sum(-1).float()


def _backbone(out: int | None = None) -> list[nn.Module]:
    """Return the 1 -> 64 -> 64 MLP; with ``out``, plus a linear layer that feeds a head."""
    layers: list[nn.Module] = [nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU()]
    return layers + ([nn.Linear(64, out)] if out is not None else [])


def _model(task: str, y: torch.Tensor) -> tuple[nn.Module, nn.Module]:
    if task == "vll":
        head = L.VariationalRegressionNormal(in_features=64, event_shape=1)
        head.estimate_target_stats_(y)
        return nn.Sequential(*_backbone(), head), head
    if task == "sgp":
        head = L.SparseGPRegressionNormal(in_features=64, event_shape=1)
        head.estimate_target_stats_(y)
        return nn.Sequential(*_backbone(), head), head
    if task == "bnn":
        head = L.IndependentNormal(event_shape=1).estimate_target_stats_(y)
        layers = [
            L.BayesianLinear(in_features=1, out_features=64),
            nn.SiLU(),
            L.BayesianLinear(in_features=64, out_features=64),
            nn.SiLU(),
            L.BayesianLinear(in_features=64, out_features=head.input_size),
        ]
        return nn.Sequential(*layers, head), head
    if task == "student_t":
        head = L.IndependentStudentTLearnedDf(event_shape=1).estimate_target_stats_(y)
    else:
        head = L.IndependentOrdinalLogistic(num_categories=5)
        head.estimate_class_cutpoints_(y)
    return nn.Sequential(*_backbone(head.input_size), head), head


def run(task: str, config: str, lr: float, seed: int) -> dict[str, object]:
    """Train one model for STEPS steps; return the task's measurements."""
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    x, y = _data(task, N_TRAIN + N_TEST, g)
    x_train, y_train, x_test, y_test = x[:N_TRAIN], y[:N_TRAIN], x[N_TRAIN:], y[N_TRAIN:]
    model, head = _model(task, y_train)
    if task == "sgp":
        with torch.no_grad():
            head.init_inducing_(model[:-1](x_train))
    bayes = task in ("vll", "bnn", "sgp")
    if bayes:
        loss_fn = kleros.losses.ELBOLoss(head, model, num_train=N_TRAIN)
    else:
        loss_fn = kleros.losses.NLLLoss(head)
    optimizer = opt.make_optimizer(config, model, lr)
    for _ in range(STEPS):
        idx = torch.randint(0, N_TRAIN, (BATCH,), generator=g)
        optimizer.zero_grad()
        loss = loss_fn(model(x_train[idx]), y_train[idx])
        if not torch.isfinite(loss):
            return {"task": task, "config": config, "lr": lr, "seed": seed, "error": "nan"}
        loss.backward()
        optimizer.step()
    if hasattr(optimizer, "eval"):
        optimizer.eval()
    model.eval()
    out: dict[str, object] = {"task": task, "config": config, "lr": lr, "seed": seed}
    probe = torch.tensor([[0.0], [4.0]])
    with torch.no_grad():
        if task == "bnn":
            p = kleros.infer.mc_predict(model, x_test, num_samples=64)
            lp = head.log_prob(p, y_test.expand(64, *y_test.shape)).sum(-1)
            out["nll"] = float(-(torch.logsumexp(lp, 0) - math.log(64)).mean())
            mean = head.mean(kleros.infer.mc_predict(model, probe, num_samples=256))
            out["epistemic_in"], out["epistemic_out"] = mean.std(0)[:, 0].tolist()
        else:
            p = model(x_test)
            out["nll"] = float(head.nll(p, y_test).mean())
            q = model(probe)
            if task in ("vll", "sgp"):
                out["noise"] = float(head.noise_stddev(q)[0, 0])
                out["epistemic_in"], out["epistemic_out"] = head.epistemic_stddev(q)[:, 0].tolist()
            if task == "sgp":
                far = torch.cat([torch.rand(2000, 1) * 3 + 3, -(torch.rand(2000, 1) * 3 + 3)])
                s_in = head.ood_score(model(x_test)).reshape(-1)
                s_out = head.ood_score(model(far)).reshape(-1)
                out["auroc"] = _auroc(s_in, s_out)
            if task == "student_t":
                out["df"] = float(head.df.reshape(-1)[0])
            if task == "ordinal":
                gaps = torch.diff(head._cutpoints().reshape(-1))
                out["gap_error"] = float((gaps - torch.diff(TRUE_CUTS)).abs().max())
    return out


def _auroc(neg: torch.Tensor, pos: torch.Tensor) -> float:
    """Probability that an out-of-range score exceeds an in-range one (ties count half)."""
    scores = torch.cat([neg, pos])
    ranks = scores.argsort().argsort().double() + 1
    r_pos = ranks[len(neg) :].sum()
    n0, n1 = len(neg), len(pos)
    return float((r_pos - n1 * (n1 + 1) / 2) / (n0 * n1))


def _run(args: tuple[str, str, float, int]) -> dict[str, object]:
    try:
        return run(*args)
    except Exception as exc:  # noqa: BLE001 - a crash is a result of the configuration
        task, config, lr, seed = args
        return {"task": task, "config": config, "lr": lr, "seed": seed, "error": repr(exc)}


def main() -> None:
    """Run the tasks, or print their table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("phase", choices=["run", "report"])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument(
        "--rate", nargs="*", default=[], help="extra config=rate runs, e.g. sf_adamw=0.01"
    )
    args = parser.parse_args()
    out = HERE / "results_special.jsonl"
    rates = opt.best_rates(opt.summarise(opt.load(HERE / "results_sweep.jsonl")))
    if args.phase == "run":
        done = {(r["task"], r["config"], r["lr"], r["seed"]) for r in opt.load(out)}
        pairs = [(c, rates[c]) for c in opt.GRIDS if c in rates]
        pairs += [(k, float(v)) for k, v in (r.split("=") for r in args.rate)]
        tasks = [
            (t, c, lr, s)
            for t in args.tasks
            for c, lr in pairs
            for s in SEEDS
            if (t, c, lr, s) not in done
        ]
        print(f"{len(tasks)} runs to do; rates {rates}", flush=True)
        with mp.get_context("spawn").Pool(args.jobs) as pool, out.open("a") as f:
            for i, r in enumerate(pool.imap_unordered(_run, tasks), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"[{i}/{len(tasks)}] {r}", flush=True)
        return
    by = defaultdict(list)
    for r in opt.load(out):
        by[(r["task"], f"{r['config']}@{r['lr']:g}")].append(r)
    for task in args.tasks:
        keys = sorted(
            {k for (t, _), rs in by.items() if t == task for r in rs for k in r}
            - {"task", "config", "lr", "seed", "error"}
        )
        print(f"\n## {task} (median over seeds; failures counted)\n")
        print("| config | " + " | ".join(keys) + " | failed |")
        print("|---|" + "---|" * (len(keys) + 1))
        for config in sorted({c for t, c in by if t == task}):
            rs = by[(task, config)]
            ok = [r for r in rs if "error" not in r]
            cells = [f"{statistics.median(r[k] for r in ok):.4g}" if ok else "-" for k in keys]
            print(f"| {config} | " + " | ".join(cells) + f" | {len(rs) - len(ok)} |")


if __name__ == "__main__":
    main()
