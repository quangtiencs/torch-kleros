"""Evaluate every distribution head on numerical stability, convergence and inference support.

Writes ``benchmarks/results/head_evaluation.json`` and the table that
``docs/user_guide/evaluation.rst`` includes. Run it from the repository root:

    python benchmarks/evaluate_heads.py                       # every head
    python benchmarks/evaluate_heads.py --only IndependentGamma
    python benchmarks/evaluate_heads.py --table-only          # regenerate the table from the JSON

The measurements, and the thresholds of the verdicts, are described in the docs page.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import platform
import statistics
import tempfile
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn

import kleros

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "head_evaluation.json"
TABLE = ROOT / "docs" / "user_guide" / "evaluation_table.inc"

# Constructor arguments used for the evaluation; every other head uses event_shape=1.
SETTINGS: dict[str, dict[str, object]] = {
    "IndependentStudentT": {"df": 4.0},
    "IndependentSkewStudentT": {"df": 4.0},
    "Wishart": {"event_shape": [2, 2], "df": 5.0},
    "InverseWishart": {"event_shape": [2, 2], "df": 12.0},
    "IndependentMixtureStudentT": {"df": 4.0, "num_components": 2},
    "IndependentMixtureNormal": {"num_components": 2},
    "IndependentMixtureLaplace": {"num_components": 2},
    "IndependentMixtureLogistic": {"num_components": 2},
    "IndependentMixtureLogNormal": {"num_components": 2},
    "IndependentCategorical": {"num_categories": 3},
    "IndependentTruncatedNormal": {"low": 0.0},
    "IndependentCensoredNormal": {"low": 0.0},
    "IndependentTweedie": {"power": 1.5},
    # The likelihood target, so that the excess NLL can reach 0: a smoothed target trains a
    # wider histogram than the teacher's on purpose (design 0017).
    "IndependentHistogram": {"bounds": [-3.0, 3.0], "num_bins": 32, "target_smoothing": "none"},
    "MultivariateNormalTriL": {"event_shape": 3},
    "MultivariateNormalLowRank": {"event_shape": 3, "rank": 1},
    "MultivariateStudentTTriL": {"event_shape": 3, "df": 4.0},
    "MultivariateStudentTLowRank": {"event_shape": 3, "df": 4.0, "rank": 1},
    # A marginal head is given by class and arguments, so that the results stay JSON.
    "GaussianCopulaLowRank": {
        "marginal": {"class": "IndependentGamma", "kwargs": {"event_shape": 3}},
        "rank": 1,
    },
    "StudentTCopulaLowRank": {
        "marginal": {"class": "IndependentGamma", "kwargs": {"event_shape": 3}},
        "df": 5.0,
        "rank": 1,
    },
    "MixtureMultivariateNormalDiag": {"event_shape": 3, "num_components": 2},
    # The average of an ensemble takes the head of one member, given like a marginal.
    "EnsembleAverageDistribution": {
        "member": {"class": "IndependentNormal", "kwargs": {"event_shape": 1}},
        "ensemble_size": 4,
    },
    "Dirichlet": {"event_shape": 3},
    "PowerSpherical": {"event_shape": 3},
    "VonMisesFisher": {"event_shape": 3},
    "IndependentOrdinalLogistic": {"num_categories": 4},
    "IndependentBinomial": {"total_count": 20},
    "IndependentBetaBinomial": {"total_count": 20},
    "IndependentMixtureDiscretizedLogistic": {"num_components": 2, "low": 0, "high": 20},
    # Three labels of three classes; the conditioner's width is the raw size.
    "AnyOrderCategorical": {"event_shape": 3, "num_categories": 3, "hidden_size": 16},
    # Last-layer heads take the 32 features of the layer below; StudentT's num_train is the
    # training set size of the convergence task.
    "VariationalRegressionNormal": {"in_features": 32},
    "VariationalRegressionStudentT": {"in_features": 32, "num_train": 8000},
    "VariationalDiscriminativeClassificationCategorical": {"in_features": 32, "num_categories": 3},
    "VariationalGenerativeClassificationCategorical": {"in_features": 32, "num_categories": 3},
    "SparseGPRegressionNormal": {"in_features": 32},
    "SparseGPClassificationCategorical": {"in_features": 32, "num_categories": 3},
}
DISCRETE = {
    "IndependentBernoulli",
    "IndependentCategorical",
    "IndependentPoisson",
    "IndependentNegativeBinomial",
    "IndependentZeroInflatedPoisson",
    "IndependentZeroInflatedNegativeBinomial",
    "VariationalDiscriminativeClassificationCategorical",
    "VariationalGenerativeClassificationCategorical",
    "SparseGPClassificationCategorical",
    "IndependentOrdinalLogistic",
    "IndependentBinomial",
    "IndependentBetaBinomial",
    "IndependentDiscreteLaplace",
    "IndependentMixtureDiscretizedLogistic",
    "AnyOrderCategorical",
}
NOMINAL = {
    "IndependentCategorical",
    "AnyOrderCategorical",
    "VariationalDiscriminativeClassificationCategorical",
    "VariationalGenerativeClassificationCategorical",
    "SparseGPClassificationCategorical",
}
# Unit vectors (design 0005) and SPD matrices: no order, so no cdf and no quantiles either.
NO_ORDER = NOMINAL | {"PowerSpherical", "VonMisesFisher", "Wishart", "InverseWishart"}
# A cdf but no quantiles: a series that a root finder would repeat (design 0031, D7).
NO_QUANTILES = NO_ORDER | {"IndependentTweedie"}
# Quantiles by safeguarded Newton (incomplete gamma function, the Student's t tail of the
# skew-t, Hill's von Mises series) or Halley (incomplete beta function), designs 0009, 0023.
NEWTON = {
    "IndependentGamma",
    "IndependentHurdleGamma",
    "IndependentSkewStudentT",
    "IndependentVonMises",
}
HALLEY = {"IndependentBeta", "Dirichlet", "IndependentZeroOneInflatedBeta"}
# Bisection without a bisection_steps argument: the mixture view of the normal members.
BISECTION = {"EnsembleAverageDistribution"}
# Newton on the signed root of the divergence, then two integer bisection steps (design 0024).
SIGNED_ROOT = {
    "IndependentPoisson",
    "IndependentZeroInflatedPoisson",
    "IndependentBinomial",
    "IndependentNegativeBinomial",
    "IndependentZeroInflatedNegativeBinomial",
}

# Verdict thresholds (documented in docs/user_guide/evaluation.rst).
STABLE_LOGPROB = 1e-4  # float32 log_prob error, relative to 1 + |log_prob|
STABLE_QUANTILE = 1e-4  # float32 |F(Q(q)) - q|, the "special" tier
REMOVED = 0.9  # converged once this share of the initial excess test NLL is gone
FAST_STEPS, MODERATE_STEPS = 500, 2000

LEVELS = (0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999)
N_TRAIN, N_TEST, BATCH, STEPS, EVAL_EVERY, SEEDS = 8000, 4000, 256, 2000, 25, (0, 1, 2)


def public_heads() -> list[str]:
    """Return the names of every public head in ``kleros.layers``."""
    return sorted(
        n
        for n in kleros.layers.__all__
        if isinstance(c := getattr(kleros.layers, n), type)
        and issubclass(c, kleros.layers.DistributionHead)
        and c is not kleros.layers.DistributionHead
    )


def settings(name: str) -> dict[str, object]:
    """Return the constructor arguments of the evaluation: event_shape=1 where it exists."""
    params = inspect.signature(getattr(kleros.layers, name).__init__).parameters
    base: dict[str, object] = {"event_shape": 1} if "event_shape" in params else {}
    return {**base, **SETTINGS.get(name, {})}


def make(name: str) -> kleros.layers.DistributionHead:
    """Build a head with the evaluation settings.

    A ``marginal`` or ``member`` setting builds that head. The average of an ensemble is in
    eval mode: it is evaluated, never trained.
    """
    kwargs = dict(settings(name))
    for key in ("marginal", "member"):
        if isinstance(m := kwargs.get(key), dict):
            kwargs[key] = getattr(kleros.layers, m["class"])(**m["kwargs"])
    head = getattr(kleros.layers, name)(**kwargs)
    return head.eval() if ensemble(head) else head


def ensemble(head: kleros.layers.DistributionHead) -> bool:
    """Whether the head averages the members of an ensemble: raw is [B, k, input_size]."""
    return isinstance(head, kleros.layers.EnsembleAverageDistribution)


def raw_shape(head: kleros.layers.DistributionHead, n: int) -> tuple[int, ...]:
    """Return the shape of ``n`` raw rows: one vector per member for the average of an ensemble."""
    if ensemble(head):
        return (n, head.ensemble_size, head.input_size)
    return (n, head.input_size)


class _Members(nn.Module):
    """Map ``[B, width]`` to raw ``[B, k, input_size]``: one linear output per member."""

    def __init__(self, width: int, head: kleros.layers.DistributionHead, same: bool) -> None:
        super().__init__()
        self.k, self.n, self.same = head.ensemble_size, head.input_size, same
        self.linear = nn.Linear(width, self.n if same else self.k * self.n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.same:  # a teacher whose members are equal: its average is one member
            return out.unsqueeze(-2).expand(*out.shape[:-1], self.k, self.n)
        return out.unflatten(-1, (self.k, self.n))


def output_layer(head: kleros.layers.DistributionHead, width: int, same: bool = False) -> nn.Module:
    """Return the layer that feeds the head: ``nn.Linear``, or one output per member."""
    return _Members(width, head, same) if ensemble(head) else nn.Linear(width, head.input_size)


def bayesian(head: kleros.layers.DistributionHead) -> bool:
    """Whether the head owns a Bayesian last layer: it trains with ELBOLoss (design 0002)."""
    return isinstance(head, kleros.layers.BayesianModule)


def crps_trained(head: kleros.layers.DistributionHead) -> bool:
    """Whether the head trains with CRPSLoss because NLLLoss refuses it (design 0010)."""
    return head.has_crps and head._nll_error is not None


def ensemble_loss(head: kleros.layers.DistributionHead, reduction: str = "mean"):
    """Return the mean of the members' losses, each on its own prediction (design 0018)."""
    member_loss = kleros.losses.NLLLoss(
        head.member, reduction=reduction, validate=reduction == "mean"
    )

    def loss(p, y):
        out = member_loss(p, head.member_target(y))
        return out.mean(-1) if reduction == "none" else out

    return loss


def per_sample_loss(head: kleros.layers.DistributionHead):
    """Return the per-sample training loss: NLLLoss, CRPSLoss or a last-layer head's bound."""
    if ensemble(head):
        return ensemble_loss(head, "none")
    if crps_trained(head):
        return kleros.losses.CRPSLoss(head, reduction="none", validate=False)
    if not bayesian(head):
        return kleros.losses.NLLLoss(head, reduction="none", validate=False)
    e = len(head.event_shape)

    def loss(p, y):
        term = head.train_nll(p, y)
        return term.sum(tuple(range(term.ndim - e, term.ndim))) if e else term

    return loss


def elements(head: kleros.layers.DistributionHead) -> int:
    """Return the number of target elements per sample."""
    return math.prod(head.event_shape) if head.event_shape else 1


def _valid_rows(head, p, y) -> torch.Tensor:
    lp = head.log_prob(p, y)
    lp = lp.reshape(lp.shape[0], -1) if lp.ndim > 1 else lp[:, None]
    return torch.isfinite(lp).all(-1)


# ---------------------------------------------------------------- numerical stability


def _accuracy(name: str, head, spread: float, g: torch.Generator) -> dict[str, float]:
    """Return float32 errors against float64 at the same float32-rounded params and targets."""
    n = 1024
    out: dict[str, float] = {}
    p32 = head(torch.randn(raw_shape(head, n), generator=g) * spread)
    with torch.no_grad():
        y = head.sample(p32, generator=g)
    p64 = {k: v.detach().double() for k, v in p32.items()}
    keep = _valid_rows(head, p64, y.double())
    with torch.no_grad():
        lp32 = head.log_prob({k: v[keep] for k, v in p32.items()}, y[keep]).double()
        lp64 = head.log_prob({k: v[keep] for k, v in p64.items()}, y[keep].double())
    out["logprob_f32_error"] = float(((lp32 - lp64).abs() / (1 + lp64.abs())).max())
    if name in NO_QUANTILES:
        return out
    with torch.no_grad():
        q32 = head.quantiles(p32, LEVELS).double()
        q64 = head.quantiles(p64, LEVELS)
        if name in DISCRETE:
            # Correct when equal to float64, or one off where the cdf jumps within the
            # accuracy of the "special" tier of q, as the contract tests allow.
            eps = STABLE_QUANTILE
            ok = q32 == q64
            for i, q in enumerate(LEVELS):
                k = q32[..., i].contiguous()
                at = head.cdf(p64, k) >= q - eps
                below = head.cdf(p64, k - 1) < q + eps
                ok[..., i] |= at & below
            out["quantile_f32_exact"] = float(ok.double().mean())
            return out
        # Format floor, as in the contract tests: skip levels whose exact quantile float32
        # cannot represent, or whose rounding to float32 alone misses the tolerance.
        info = torch.finfo(torch.float32)
        representable = (q64.abs() < info.max) & ((q64 == 0) | (q64.abs() > info.tiny))
        worst, kept = 0.0, 0
        for i, q in enumerate(LEVELS):
            rounded = q64[..., i].float().double().contiguous()
            floor = (head.cdf(p64, rounded) - q).abs() <= STABLE_QUANTILE / 2
            keep_q = representable[..., i] & floor
            err = (head.cdf(p64, q32[..., i].contiguous()) - q).abs()[keep_q]
            kept += int(keep_q.sum())
            worst = max(worst, float(err.max()) if err.numel() else 0.0)
    out["quantile_f32_error"] = worst
    out["quantile_f32_kept"] = kept / q64.numel()
    return out


def stability(name: str) -> dict[str, object]:
    """Measure finite losses at extreme raw values and float32 accuracy."""
    head = make(name)
    g = torch.Generator().manual_seed(0)
    p32 = head(torch.randn(raw_shape(head, 1024), generator=g))
    with torch.no_grad():
        y = head.sample(p32, generator=g)
    y = y[_valid_rows(head, p32, y)]
    out: dict[str, object] = {}
    loss_fn = per_sample_loss(head)
    for scale in (10, 30):
        raw = (torch.randn(raw_shape(head, y.shape[0]), generator=g) * scale).requires_grad_()
        loss = loss_fn(head(raw), y)
        finite = torch.isfinite(loss)
        (grad,) = torch.autograd.grad(torch.where(finite, loss, 0.0).sum(), raw)
        out[f"finite_loss_x{scale}"] = float(finite.double().mean())
        out[f"finite_grad_x{scale}"] = float(torch.isfinite(grad).all(-1).double().mean())
    for label, spread in (("typical", 1.0), ("wide", 3.0)):
        out.update({f"{k}_{label}": v for k, v in _accuracy(name, head, spread, g).items()})
    return out


# ---------------------------------------------------------------- convergence


def _score(head, p, y: torch.Tensor) -> float:
    """Return the mean test loss in the head's objective: the NLL, or the standardised CRPS."""
    with torch.no_grad():
        if crps_trained(head):
            return float(kleros.losses.CRPSLoss(head, validate=False)(p, y))
        return float(head.nll(p, y).mean())


def _excess(model, head, x: torch.Tensor, y: torch.Tensor, true_score: float) -> float:
    """Return the test loss (predictive) above the true model's, per target element."""
    with torch.no_grad():
        return (_score(head, model(x), y) - true_score) / elements(head)


def _sparse_gp_teacher(head, features: torch.Tensor) -> None:
    """Give a sparse GP teacher a function: inducing values N(0, 1) with variance 0.01."""
    head.init_inducing_(features)
    M = head.num_inducing
    with torch.no_grad():
        head.inducing_loc.normal_()
        rows, cols = torch.tril_indices(M, M)
        raw = torch.zeros(1, M * (M + 1) // 2)
        raw[:, rows == cols] = math.log(math.expm1(0.1))  # L_S = 0.1 I
        head.scale_tril_raw.copy_(raw)


def _conditioner_teacher(head) -> None:
    """Give a joint label head's own conditioner N(0, 1) weights (design 0037).

    At its starting weights the conditioner's logits are small, so the teacher's labels are
    nearly uniform and independent: there would be little to learn.
    """
    with torch.no_grad():
        for w in head.parameters():
            w.normal_()


def convergence(name: str) -> dict[str, object]:
    """Train a student on a teacher of the same family; record the excess test loss."""
    curves, steps_to, dropped = [], [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        teacher_head = make(name)
        last = output_layer(teacher_head, 32, same=True)
        teacher = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), last)
        out = last.linear if ensemble(teacher_head) else last
        with torch.no_grad():  # raw outputs that vary by about +-1.5 across the inputs
            nn.init.normal_(teacher[0].weight, std=1.0)
            nn.init.normal_(out.weight, std=1.5 / math.sqrt(32))
            nn.init.zeros_(out.bias)
        x = torch.rand(N_TRAIN + N_TEST + 1000, 4) * 2 - 1
        if hasattr(teacher_head, "init_inducing_"):
            _sparse_gp_teacher(teacher_head, teacher(x).detach())
        if isinstance(teacher_head, kleros.layers.AnyOrderCategorical):
            _conditioner_teacher(teacher_head)
        with torch.no_grad():
            p_true = teacher_head(teacher(x))
            y = teacher_head.sample(p_true)
        # float32 can round a draw out of the support (a Dirichlet share far below 1e-38
        # becomes 0); such targets have no likelihood, so they are dropped and counted.
        keep = _valid_rows(teacher_head, p_true, y)
        dropped.append(float(1 - keep[: N_TRAIN + N_TEST].double().mean()))
        x, y = x[keep][: N_TRAIN + N_TEST], y[keep][: N_TRAIN + N_TEST]
        p_true = {k: v[keep][: N_TRAIN + N_TEST] for k, v in p_true.items()}
        x_train, x_test, y_train, y_test = x[:N_TRAIN], x[N_TRAIN:], y[:N_TRAIN], y[N_TRAIN:]
        p_test = {k: v[N_TRAIN:] for k, v in p_true.items()}
        head = make(name)
        if (head.member if ensemble(head) else head)._has_buffers:  # the member standardises
            head.estimate_target_stats_(y_train)
        # The CRPS is in the student's standardised units, so the student's head scores
        # the teacher's distribution parameters too.
        true_score = _score(head if crps_trained(head) else teacher_head, p_test, y_test)
        model = nn.Sequential(
            nn.Linear(4, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            output_layer(head, 64),
            head,
        )
        if hasattr(head, "init_inducing_"):  # a sparse GP head (design 0006)
            with torch.no_grad():
                head.init_inducing_(model[:-1](x_train))
        if ensemble(head):
            loss_fn = ensemble_loss(head)
        elif bayesian(head):
            loss_fn = kleros.losses.ELBOLoss(head, model, num_train=N_TRAIN)
        elif crps_trained(head):
            loss_fn = kleros.losses.CRPSLoss(head)
        else:
            loss_fn = kleros.losses.NLLLoss(head)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
        gen = torch.Generator().manual_seed(seed)

        test = (model, head, x_test, y_test, true_score)
        curve, reached = [_excess(*test)], None
        for step in range(1, STEPS + 1):
            idx = torch.randint(0, N_TRAIN, (BATCH,), generator=gen)
            optimizer.zero_grad()
            loss_fn(model(x_train[idx]), y_train[idx]).backward()
            optimizer.step()
            if step % EVAL_EVERY == 0:
                curve.append(_excess(*test))
                if reached is None and curve[-1] <= (1 - REMOVED) * curve[0]:
                    reached = step
        curves.append(curve)
        steps_to.append(reached)
    done = [s for s in steps_to if s is not None]
    return {
        "metric": "CRPS" if crps_trained(make(name)) else "NLL",
        "steps_to_threshold": steps_to,
        "median_steps": statistics.median(done) if len(done) == len(SEEDS) else None,
        "excess_at_start": statistics.median(c[0] for c in curves),
        "excess_at_500": statistics.median(c[FAST_STEPS // EVAL_EVERY] for c in curves),
        "excess_at_2000": statistics.median(c[-1] for c in curves),
        "dropped_targets": max(dropped),
        "curves": [[round(v, 5) for v in c] for c in curves],
    }


# ---------------------------------------------------------------- inference support


def _latency(fn: Callable[[], object], repeats: int = 20) -> float:
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1e3


def inference(name: str, aoti: bool) -> dict[str, object]:
    """Record the inference methods, export every format, and time them."""
    import onnx
    import onnxruntime as ort

    head = make(name)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), output_layer(head, 32), head).eval()
    x = torch.randn(1024, 4)
    bisects = "bisection_steps" in inspect.signature(type(head).__init__).parameters
    if name in NO_QUANTILES:
        method = "none"
    elif name in NEWTON:
        method = "Newton"
    elif name in HALLEY:
        method = "Halley"
    elif name in BISECTION:
        method = "bisection"
    elif name in SIGNED_ROOT:
        method = "signed root"
    elif bisects:
        method = "integer bisection" if name in DISCRETE else "bisection"
    else:
        method = "closed form"
    out: dict[str, object] = {
        "cdf": name not in NO_ORDER,
        "quantiles": method,
        "rsample": head.has_rsample,
        "summaries": list(head.supported_summaries()),
        "served": list(head.default_summaries()) + [f"q{q}" for q in head.default_quantiles()],
    }

    def eager() -> None:
        with torch.no_grad():
            p = model(x)
            for s in head.default_summaries():
                getattr(head, s)(p)
            if head.default_quantiles():
                head.quantiles(p, head.default_quantiles())

    out["eager_ms"] = _latency(eager)
    folder = Path(tempfile.mkdtemp())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start = time.perf_counter()
        kleros.serving.export_onnx(model, x[:8], folder / "m.onnx")
        out["onnx_export_s"] = time.perf_counter() - start
    out["onnx_nodes"] = len(onnx.load(folder / "m.onnx").graph.node)
    out["onnx_kb"] = os.path.getsize(folder / "m.onnx") / 1e3
    session = ort.InferenceSession(str(folder / "m.onnx"))
    feed = {"x": x.numpy()}
    out["onnx_ms"] = _latency(lambda: session.run(None, feed))
    kleros.serving.export_pt2(model, x[:8], folder / "m.pt2")
    program = kleros.serving.load_pt2(folder / "m.pt2")
    out["pt2_ms"] = _latency(lambda: program(x))
    if aoti:
        start = time.perf_counter()
        kleros.serving.export_pt2(model, x[:8], folder / "a.pt2", aoti=True)
        out["aoti_compile_s"] = time.perf_counter() - start
        compiled = kleros.serving.load_pt2(folder / "a.pt2")
        out["aoti_ms"] = _latency(lambda: compiled(x))
    return out


# ---------------------------------------------------------------- verdicts and table


def verdicts(r: dict[str, dict]) -> dict[str, str]:
    """Turn the measurements into the verdicts of the docs page."""
    s, c = r["stability"], r["convergence"]
    problems = []
    if any(v != v for curve in c["curves"] for v in curve):  # NaN
        problems.append("NaN during training")
    if s["finite_loss_x10"] < 1 or s["finite_grad_x10"] < 1:
        problems.append("non-finite at raw x10")
    if s["logprob_f32_error_typical"] > STABLE_LOGPROB:
        problems.append("float32 log_prob")
    if (
        s.get("quantile_f32_error_typical", 0.0) > STABLE_QUANTILE
        or s.get("quantile_f32_exact_typical", 1.0) < 1
    ):
        problems.append("float32 quantiles")
    if problems:
        stable = "limited: " + ", ".join(problems)
    elif s["finite_loss_x30"] == 1 and s["finite_grad_x30"] == 1:
        stable = "stable"
    else:
        stable = "stable to raw x10"
    steps = c["median_steps"]
    if steps is not None and steps <= FAST_STEPS:
        speed = "fast"
    elif steps is not None and steps <= MODERATE_STEPS:
        speed = "moderate"
    else:
        speed = "slow"
    return {"stability": stable, "convergence": speed}


def _quantile_cell(s: dict) -> str:
    if "quantile_f32_exact_typical" in s:
        return (
            f"quantiles exact {s['quantile_f32_exact_typical']:.0%} "
            f"(wide {s['quantile_f32_exact_wide']:.0%})"
        )
    if "quantile_f32_error_typical" in s:
        return (
            f"quantiles {s['quantile_f32_error_typical']:.0e} "
            f"(wide {s['quantile_f32_error_wide']:.0e})"
        )
    return "no quantiles"


def write_table(results: dict[str, dict]) -> None:
    """Write the list-table that docs/user_guide/evaluation.rst includes."""
    rows = [
        "..  Generated by benchmarks/evaluate_heads.py; do not edit by hand.",
        "",
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 24 28 20 28",
        "",
        "   * - Head",
        "     - Numerical stability (float32)",
        "     - Convergence",
        "     - Inference support (batch of 1024)",
    ]
    for name in public_heads():
        r = results[name]
        s, c, i = r["stability"], r["convergence"], r["inference"]
        v = verdicts(r)
        steps = "> 2000" if c["median_steps"] is None else f"{c['median_steps']:.0f}"
        aoti = f"; AOTI {i['aoti_ms']:.2f} ms" if "aoti_ms" in i else ""
        rows += [
            f"   * - :class:`~kleros.layers.{name}`",
            f"     - **{v['stability']}**. Finite gradients at raw x30: "
            f"{s['finite_grad_x30']:.1%}. log_prob {s['logprob_f32_error_typical']:.0e} "
            f"(wide {s['logprob_f32_error_wide']:.0e}); {_quantile_cell(s)}",
            f"     - **{v['convergence']}**. Steps to remove 90% of the excess "
            f"{c.get('metric', 'NLL')}: {steps}. "
            f"Excess at start "
            f"{c['excess_at_start']:.2f}, at 2000 steps {c['excess_at_2000']:.3f}",
            f"     - Quantiles: {i['quantiles']}; rsample: {'yes' if i['rsample'] else 'no'}. "
            f"Eager {i['eager_ms']:.2f} ms; ONNX {i['onnx_ms']:.2f} ms ({i['onnx_nodes']} "
            f"nodes); .pt2 {i['pt2_ms']:.2f} ms{aoti}",
        ]
    TABLE.write_text("\n".join(rows) + "\n")


def main() -> None:
    """Evaluate the requested heads, update the JSON and write the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="*", default=None, help="evaluate these heads only")
    parser.add_argument("--table-only", action="store_true", help="only regenerate the table")
    parser.add_argument("--no-aoti", action="store_true", help="skip AOTInductor compilation")
    parser.add_argument(
        "--parts",
        nargs="*",
        default=["stability", "convergence", "inference"],
        help="recompute only these parts and keep the others from the JSON",
    )
    args = parser.parse_args()
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    results.pop("_meta", None)
    if not args.table_only:
        names = args.only or public_heads()
        unknown = set(names) - set(public_heads())
        if unknown:
            raise SystemExit(f"unknown heads {sorted(unknown)}; choose from {public_heads()}")
        for name in names:
            start = time.perf_counter()
            entry = dict(results.get(name, {}))
            entry["settings"] = settings(name)
            if "stability" in args.parts:
                entry["stability"] = stability(name)
            if "convergence" in args.parts:
                entry["convergence"] = convergence(name)
            if "inference" in args.parts:
                entry["inference"] = inference(name, aoti=not args.no_aoti)
            results[name] = entry
            took = time.perf_counter() - start
            print(f"{name}: {verdicts(results[name])} ({took:.0f} s)", flush=True)
        meta = {
            "kleros_version": kleros.__version__,
            "torch_version": torch.__version__,
            "machine": f"{platform.system()} {platform.machine()}",
            "threads": torch.get_num_threads(),
        }
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        ordered = {"_meta": meta, **dict(sorted(results.items()))}
        RESULTS.write_text(json.dumps(ordered, indent=1) + "\n")
    missing = sorted(set(public_heads()) - set(results))
    if missing:
        raise SystemExit(f"no results for {missing}; run with --only {' '.join(missing)}")
    write_table(results)


if __name__ == "__main__":
    main()
