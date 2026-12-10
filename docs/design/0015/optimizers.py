"""Design 0015 prototype: which optimizer trains kleros models best.

Runs the teacher-student task of ``benchmarks/evaluate_heads.py`` (``convergence``): a
student network learns the conditional distribution of a teacher of the same family, and
the excess test loss over the teacher's is recorded every 25 steps. Only the optimizer
changes between configurations.

Configurations
--------------
adam          torch.optim.Adam on every parameter (what the docs use today)
adamw_all     torch.optim.AdamW(model.parameters()) with its default weight_decay=0.01
adamw_all_0.1 the same with weight_decay=0.1
adamw_groups  AdamW, weight_decay=0.1 on the weight matrices of plain nn.Linear layers only;
              no decay on biases or on the parameters that kleros layers own (posteriors,
              inducing points, cutpoints, df, lengthscales)
muon          torch.optim.Muon on the hidden weight matrices (not the first layer, not the
              layer that feeds the head), adjust_lr_fn="match_rms_adamw", weight_decay=0.1;
              adamw_groups on everything else
lion          Lion (Chen et al. 2023), groups as adamw_groups, weight_decay=1.0 on matrices
sf_adamw      Schedule-Free AdamW (Defazio et al. 2024), groups as adamw_groups, 100 warm-up
              steps; evaluated at its averaged iterate (optimizer.eval())

Lion and Schedule-Free AdamW are written out below from their papers, so the prototype
needs nothing beyond the repository's dependencies.

Usage, from the repository root::

    python docs/design/0015/optimizers.py sweep --jobs 6     # learning-rate grid, 15 heads
    python docs/design/0015/optimizers.py full --jobs 6      # every head, the chosen rates
    python docs/design/0015/optimizers.py report             # tables from the results

Results are appended to ``docs/design/0015/results_<phase>.jsonl``, one line per run, and
runs already there are skipped, so an interrupted phase resumes.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import statistics
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "benchmarks"))
import evaluate_heads as eh  # noqa: E402

import kleros  # noqa: E402

SEEDS = (0, 1, 2)
SWEEP_HEADS = [
    "IndependentNormal",
    "IndependentStudentTLearnedDf",
    "IndependentGamma",
    "IndependentBeta",
    "IndependentMixtureNormal",
    "IndependentNegativeBinomial",
    "IndependentOrdinalLogistic",
    "IndependentSplineQuantile",
    "MultivariateNormalTriL",
    "Dirichlet",
    "VonMisesFisher",
    "Wishart",
    "VariationalRegressionNormal",
    "VariationalDiscriminativeClassificationCategorical",
    "SparseGPRegressionNormal",
]
ADAM_GRID = (1e-3, 3e-3, 1e-2)
LION_GRID = (1e-4, 3e-4, 1e-3, 3e-3)  # widened: 1e-3 was best at the edge
GRIDS = {
    "adam": ADAM_GRID,
    "adamw_all": ADAM_GRID,
    "adamw_all_0.1": ADAM_GRID,
    "adamw_groups": ADAM_GRID,
    "muon": ADAM_GRID,
    "lion": LION_GRID,
    "sf_adamw": (1e-3, 3e-3, 1e-2, 3e-2),  # widened: 1e-2 was best at the edge
}


# ---------------------------------------------------------------- parameter groups


def _linear_weights(model: nn.Module) -> list[nn.Parameter]:
    """Weight matrices of the plain ``nn.Linear`` layers, in order."""
    return [m.weight for m in model.modules() if type(m) is nn.Linear]


def _split(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """(matrices to decay, everything else) as in ``adamw_groups``."""
    decay = _linear_weights(model)
    ids = {id(p) for p in decay}
    return decay, [p for p in model.parameters() if id(p) not in ids]


def make_optimizer(config: str, model: nn.Module, lr: float) -> torch.optim.Optimizer:
    """Build the optimizer of one configuration."""
    if config == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    if config == "adamw_all":
        return torch.optim.AdamW(model.parameters(), lr=lr)  # weight_decay=0.01
    if config == "adamw_all_0.1":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    decay, rest = _split(model)
    if config == "adamw_groups":
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
            lr=lr,
        )
    if config == "muon":
        # Not the input layer, and not the layer that feeds the head; a last-layer head
        # (one with ``in_features``) owns its final layer, so every later matrix is hidden.
        last_layer_head = hasattr(list(model.modules())[-1], "in_features")
        hidden = decay[1:] if last_layer_head else decay[1:-1]
        hidden_ids = {id(p) for p in hidden}
        outer = [p for p in decay if id(p) not in hidden_ids]
        adamw = torch.optim.AdamW(
            [{"params": outer, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
            lr=lr,
        )
        if not hidden:  # e.g. a fully Bayesian network: Muon has nothing to act on
            return adamw
        muon = torch.optim.Muon(hidden, lr=lr, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
        return _Chain(muon, adamw)
    if config == "lion":
        return Lion(
            [{"params": decay, "weight_decay": 1.0}, {"params": rest, "weight_decay": 0.0}],
            lr=lr,
        )
    if config == "sf_adamw":
        opt = ScheduleFreeAdamW(
            [{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
            lr=lr,
            warmup_steps=100,
        )
        opt.train()
        return opt
    raise ValueError(f"unknown configuration {config!r}")


class Lion(torch.optim.Optimizer):
    """Lion (Chen et al. 2023, arXiv:2302.06675, Algorithm 2), decoupled weight decay."""

    def __init__(self, params, lr: float = 1e-4, betas=(0.9, 0.99), weight_decay: float = 0.0):
        super().__init__(params, {"lr": lr, "betas": betas, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self) -> None:
        """Take one step on every parameter that has a gradient."""
        for group in self.param_groups:
            lr, (b1, b2), wd = group["lr"], group["betas"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                m = self.state[p].setdefault("exp_avg", torch.zeros_like(p))
                p.mul_(1 - lr * wd)
                p.add_((m * b1 + p.grad * (1 - b1)).sign_(), alpha=-lr)
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


class ScheduleFreeAdamW(torch.optim.Optimizer):
    """Schedule-Free AdamW (Defazio et al. 2024, arXiv:2405.15682, Algorithm 1).

    The parameters hold the interpolation ``y = beta1 x + (1 - beta1) z`` where the
    gradient is taken; ``eval()`` swaps in the averaged iterate ``x`` and ``train()``
    swaps ``y`` back. Averaging weights are ``lr_max ** 2`` as in the authors' code.
    """

    def __init__(
        self,
        params,
        lr: float = 2.5e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        warmup_steps: int = 0,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "warmup_steps": warmup_steps,
            "k": 0,
            "lr_max": 0.0,
            "weight_sum": 0.0,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self) -> None:
        """Take one step at ``y``; update ``z``, the average ``x``, and ``y``."""
        for group in self.param_groups:
            k, (b1, b2) = group["k"], group["betas"]
            warm = group["warmup_steps"]
            lr = group["lr"] * (min(1.0, (k + 1) / warm) if warm else 1.0)
            group["lr_max"] = max(group["lr_max"], lr)
            weight = group["lr_max"] ** 2
            group["weight_sum"] += weight
            c = weight / group["weight_sum"]
            bias2 = 1 - b2 ** (k + 1)
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["z"], st["x"] = p.clone(), p.clone()
                    st["v"] = torch.zeros_like(p)
                st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                update = p.grad / ((st["v"] / bias2).sqrt() + group["eps"])
                update.add_(p, alpha=group["weight_decay"])  # decay at y, as in the paper
                st["z"].add_(update, alpha=-lr)
                st["x"].lerp_(st["z"], c)
                p.copy_(st["x"].lerp(st["z"], 1 - b1))
            group["k"] = k + 1

    @torch.no_grad()
    def eval(self) -> None:
        """Put the averaged iterate ``x`` into the parameters, for evaluation."""
        for group in self.param_groups:
            for p in group["params"]:
                if self.state[p]:
                    p.copy_(self.state[p]["x"])

    @torch.no_grad()
    def train(self) -> None:
        """Put the gradient point ``y`` back into the parameters, for training."""
        b1 = self.param_groups[0]["betas"][0]
        for group in self.param_groups:
            for p in group["params"]:
                if self.state[p]:
                    p.copy_(self.state[p]["x"].lerp(self.state[p]["z"], 1 - b1))


class _Chain:
    """Step several optimizers as one (Muon on matrices, AdamW on the rest)."""

    def __init__(self, *optimizers: torch.optim.Optimizer) -> None:
        self.optimizers = optimizers

    def zero_grad(self) -> None:
        for o in self.optimizers:
            o.zero_grad()

    def step(self) -> None:
        for o in self.optimizers:
            o.step()


# ---------------------------------------------------------------- one run


def run(name: str, config: str, lr: float, seed: int) -> dict[str, object]:
    """Train one student; return its excess test loss curve (the benchmark's task)."""
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    torch.manual_seed(seed)
    teacher_head = eh.make(name)
    teacher = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, teacher_head.input_size))
    with torch.no_grad():
        nn.init.normal_(teacher[0].weight, std=1.0)
        nn.init.normal_(teacher[2].weight, std=1.5 / math.sqrt(32))
        nn.init.zeros_(teacher[2].bias)
    x = torch.rand(eh.N_TRAIN + eh.N_TEST + 1000, 4) * 2 - 1
    if hasattr(teacher_head, "init_inducing_"):
        eh._sparse_gp_teacher(teacher_head, teacher(x).detach())
    with torch.no_grad():
        p_true = teacher_head(teacher(x))
        y = teacher_head.sample(p_true)
    keep = eh._valid_rows(teacher_head, p_true, y)
    n = eh.N_TRAIN + eh.N_TEST
    x, y = x[keep][:n], y[keep][:n]
    p_true = {k: v[keep][:n] for k, v in p_true.items()}
    x_train, x_test = x[: eh.N_TRAIN], x[eh.N_TRAIN :]
    y_train, y_test = y[: eh.N_TRAIN], y[eh.N_TRAIN :]
    p_test = {k: v[eh.N_TRAIN :] for k, v in p_true.items()}
    head = eh.make(name)
    if head._has_buffers:
        head.estimate_target_stats_(y_train)
    true_score = eh._score(head if eh.crps_trained(head) else teacher_head, p_test, y_test)
    model = nn.Sequential(
        nn.Linear(4, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, head.input_size),
        head,
    )
    if hasattr(head, "init_inducing_"):
        with torch.no_grad():
            head.init_inducing_(model[:-1](x_train))
    if eh.bayesian(head):
        loss_fn = kleros.losses.ELBOLoss(head, model, num_train=eh.N_TRAIN)
    elif eh.crps_trained(head):
        loss_fn = kleros.losses.CRPSLoss(head)
    else:
        loss_fn = kleros.losses.NLLLoss(head)
    optimizer = make_optimizer(config, model, lr)
    gen = torch.Generator().manual_seed(seed)

    def excess() -> float:
        if hasattr(optimizer, "eval"):
            optimizer.eval()
        value = eh._excess(model, head, x_test, y_test, true_score)
        if hasattr(optimizer, "train"):
            optimizer.train()
        return value

    start = time.perf_counter()
    curve = [excess()]
    for step in range(1, eh.STEPS + 1):
        idx = torch.randint(0, eh.N_TRAIN, (eh.BATCH,), generator=gen)
        optimizer.zero_grad()
        loss_fn(model(x_train[idx]), y_train[idx]).backward()
        optimizer.step()
        if step % eh.EVAL_EVERY == 0:
            curve.append(excess())
            if not math.isfinite(curve[-1]):
                break
    return {
        "head": name,
        "config": config,
        "lr": lr,
        "seed": seed,
        "curve": [round(v, 5) for v in curve],
        "seconds": round(time.perf_counter() - start, 1),
    }


def _run(args: tuple[str, str, float, int]) -> dict[str, object]:
    try:
        return run(*args)
    except Exception as exc:  # noqa: BLE001 - a crash is a result of the configuration
        name, config, lr, seed = args
        return {"head": name, "config": config, "lr": lr, "seed": seed, "error": repr(exc)}


# ---------------------------------------------------------------- phases


def execute(tasks: list[tuple[str, str, float, int]], out: Path, jobs: int) -> None:
    """Run the tasks not yet in ``out``, appending each result as it finishes."""
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["head"], r["config"], r["lr"], r["seed"]))
    todo = [t for t in tasks if t not in done]
    print(f"{len(todo)} runs to do, {len(tasks) - len(todo)} already in {out.name}", flush=True)
    with mp.get_context("spawn").Pool(jobs) as pool, out.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(_run, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            tail = r.get("error") or f"{r['curve'][-1]:.4f} ({r['seconds']} s)"
            print(
                f"[{i}/{len(todo)}] {r['head']} {r['config']} lr={r['lr']} "
                f"seed={r['seed']}: {tail}",
                flush=True,
            )


def load(path: Path) -> list[dict[str, object]]:
    """Read the results of one phase."""
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def summarise(rows: list[dict[str, object]]) -> dict[tuple[str, str, float], dict[str, float]]:
    """Median over seeds of the excess at 500 and 2000 steps; failures as inf."""
    by = defaultdict(list)
    for r in rows:
        by[(r["head"], r["config"], r["lr"])].append(r)
    out = {}
    for key, runs in by.items():

        def at(step: int, runs=runs) -> float:
            values = []
            for r in runs:
                c = r.get("curve")
                v = c[step // eh.EVAL_EVERY] if c and len(c) > step // eh.EVAL_EVERY else math.inf
                values.append(v if math.isfinite(v) else math.inf)
            return statistics.median(values)

        out[key] = {
            "at500": at(500),
            "at2000": at(2000),
            "failed": sum("error" in r or not math.isfinite(r["curve"][-1]) for r in runs),
        }
    return out


def best_rates(summary: dict) -> dict[str, float]:
    """Per configuration, the rate with the best mean rank over the sweep heads."""
    ranks = defaultdict(list)
    heads = {h for h, _, _ in summary}
    for config, grid in GRIDS.items():
        for h in heads:
            scored = sorted(
                (summary[(h, config, lr)]["at2000"], lr)
                for lr in grid
                if (h, config, lr) in summary
            )
            for rank, (_, lr) in enumerate(scored):
                ranks[(config, lr)].append(rank)
    best = {}
    for config, grid in GRIDS.items():
        means = {lr: statistics.mean(ranks[(config, lr)]) for lr in grid if ranks[(config, lr)]}
        if means:
            best[config] = min(means, key=means.get)
    return best


def report() -> None:
    """Print the sweep grid, the chosen rates and the table of the full phase."""
    sweep = summarise(load(HERE / "results_sweep.jsonl"))
    if sweep:
        print("## Sweep: median excess at 2000 steps (rows: head, columns: config@lr)\n")
        for config, grid in GRIDS.items():
            for lr in grid:
                cells = [sweep.get((h, config, lr), {}).get("at2000") for h in SWEEP_HEADS]
                if any(c is not None for c in cells):
                    print(
                        f"{config}@{lr:g}: "
                        + " ".join("  -   " if c is None else f"{c:6.3f}" for c in cells)
                    )
        print("\nbest rates:", best_rates(sweep))
    full = summarise(load(HERE / "results_full.jsonl"))
    if full:
        rates = best_rates(sweep)
        heads = sorted({h for h, _, _ in full})
        configs = [c for c in GRIDS if any((h, c, rates.get(c)) in full for h in heads)]
        print("\n## Full: median excess at 2000 steps\n")
        print("| head | " + " | ".join(configs) + " |")
        print("|---|" + "---|" * len(configs))
        wins = defaultdict(int)
        for h in heads:
            cells = [full.get((h, c, rates[c])) for c in configs]
            values = [c["at2000"] if c else math.inf for c in cells]
            best = min(values)
            for c, v in zip(configs, values, strict=True):
                if v <= best + 0.005:
                    wins[c] += 1
            print(
                f"| {h} | "
                + " | ".join("fail" if not math.isfinite(v) else f"{v:.4f}" for v in values)
                + " |"
            )
        print("\nwithin 0.005 of the best:", dict(wins))


def main() -> None:
    """Run one phase."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("phase", choices=["sweep", "full", "report"])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--configs", nargs="*", default=list(GRIDS))
    parser.add_argument("--heads", nargs="*", default=None)
    parser.add_argument(
        "--rate", nargs="*", default=[], help="override a chosen rate, e.g. sf_adamw=0.01"
    )
    args = parser.parse_args()
    configs = args.configs
    if args.phase == "report":
        report()
        return
    if args.phase == "sweep":
        heads = args.heads or SWEEP_HEADS
        tasks = [(h, c, lr, s) for h in heads for c in configs for lr in GRIDS[c] for s in SEEDS]
    else:
        rates = best_rates(summarise(load(HERE / "results_sweep.jsonl")))
        rates.update({k: float(v) for k, v in (r.split("=") for r in args.rate)})
        heads = args.heads or eh.public_heads()
        tasks = [(h, c, rates[c], s) for h in heads for c in configs if c in rates for s in SEEDS]
    execute(tasks, HERE / f"results_{args.phase}.jsonl", args.jobs)


if __name__ == "__main__":
    main()
