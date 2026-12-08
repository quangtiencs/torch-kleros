"""Print the tables of appendices B and C of design 0011 from the result files."""

import glob
import json
import statistics

LOSSES = ("NLL", "CRPS", "CRPS from 2 x 16 draws", "pinball, 19 levels")
NAMES = {
    "NLL": "`NLLLoss`",
    "CRPS": "**`CRPSLoss`**",
    "CRPS from 2 x 16 draws": "CRPS from 2 × 16 draws",
    "pinball, 19 levels": "pinball, 19 levels",
}
# A fit has converged when its excess score over the true distribution is below these.
CRPS_WITHIN, NLL_WITHIN = 0.05, 0.05  # of the true CRPS; nats


def mean(runs: list[dict], key: str) -> float:
    return statistics.fmean(r[key] for r in runs)


def reached(run: dict, key: str) -> float:
    """Return the first recorded step from which the excess score stays below its threshold."""
    curve = run["curve"]
    true = run[f"curve_true_{key}"]
    limit = CRPS_WITHIN * true if key == "crps" else NLL_WITHIN
    below = [value - true <= limit for value in curve[key]]
    if not below[-1]:
        return float("inf")
    last_above = max((i for i, ok in enumerate(below) if not ok), default=-1)
    return curve["step"][last_above + 1]


def steps(runs: list[dict], key: str) -> str:
    values = [reached(r, key) for r in runs]
    if all(v == float("inf") for v in values):
        return "never"
    if any(v == float("inf") for v in values):
        return f"{sum(v != float('inf') for v in values)} of {len(values)} seeds"
    return f"{statistics.fmean(values):.0f}"


def at(runs: list[dict], step: int) -> float:
    return statistics.fmean(r["curve"]["central"][r["curve"]["step"].index(step)] for r in runs)


def excess(runs: list[dict]) -> float:
    """Return the excess test CRPS in per cent of the CRPS of the true distribution."""
    return 100 * (mean(runs, "crps") - mean(runs, "true_crps")) / mean(runs, "true_crps")


def fits(fit: dict) -> None:
    print(
        "| Task | Loss | central | extreme | excess CRPS | excess NLL | coverage of 90 % "
        "| central at 250, 500, 1000 steps | steps to 5 % excess CRPS | steps to 0.05 excess NLL "
        "| largest gradient norm |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for task, losses in fit.items():
        for kind in LOSSES:
            if kind not in losses:
                continue
            runs = losses[kind]
            central = [r["central"] for r in runs]
            bad = sum(r["non_finite_steps"] for r in runs)
            print(
                f"| {task} | {NAMES[kind]} | {statistics.fmean(central):.3f} ± "
                f"{statistics.stdev(central):.3f} | {mean(runs, 'extreme'):.3f} "
                f"| {excess(runs):.2f} % | {mean(runs, 'nll') - mean(runs, 'true_nll'):.4f} "
                f"| {mean(runs, 'coverage_90'):.3f} | {at(runs, 250):.3f}, {at(runs, 500):.3f}, "
                f"{at(runs, 1000):.3f} | {steps(runs, 'crps')} | {steps(runs, 'nll')} "
                f"| {max(r['max_gradient_norm'] for r in runs):.3g}"
                + (f" ({bad} non-finite steps)" if bad else "")
                + " |"
            )


def summary(fit: dict) -> None:
    """Print the ratio of each loss to the NLL, as a geometric mean over groups of tasks."""
    groups = {
        "the head's own family, without the Cauchy task": lambda t: (
            "outliers" not in t and "head" not in t and t != "Cauchy"
        ),
        "5 % outliers in training": lambda t: "outliers" in t,
        "another family's noise, normal head": lambda t: "head" in t,
    }
    print("\n| Tasks | Loss | central | extreme | excess CRPS | excess NLL |")
    print("|---|---|---|---|---|---|")
    for label, member in groups.items():
        for kind in LOSSES[1:]:
            ratios: dict[str, list[float]] = {"central": [], "extreme": [], "crps": [], "nll": []}
            for task, losses in fit.items():
                if not member(task) or kind not in losses:
                    continue
                a, b = losses[kind], losses["NLL"]
                ratios["central"].append(mean(a, "central") / mean(b, "central"))
                ratios["extreme"].append(mean(a, "extreme") / mean(b, "extreme"))
                ratios["crps"].append(excess(a) / excess(b))
                ratios["nll"].append(
                    (mean(a, "nll") - mean(a, "true_nll")) / (mean(b, "nll") - mean(b, "true_nll"))
                )
            cells = " | ".join(
                f"{statistics.geometric_mean(v):.2f}" for v in ratios.values()
            )
            print(f"| {label} | {NAMES[kind]} ({len(ratios['crps'])} tasks) | {cells} |")


def learning_rates(fit: dict) -> None:
    files = sorted(glob.glob("results/lr-*.json"), key=lambda f: float(f[11:-5]))
    rates = {float(f[11:-5]): json.load(open(f)) for f in files}
    rates[3e-3] = fit
    order = sorted(rates)
    for title, cell in (
        ("central quantile error", lambda runs: f"{mean(runs, 'central'):.3f}"),
        ("excess CRPS", lambda runs: f"{excess(runs):.2f} %"),
    ):
        print(f"\n**{title}, `NLLLoss` / `CRPSLoss`**\n")
        print("| Task | " + " | ".join(f"lr = {lr:g}" for lr in order) + " |")
        print("|---|" + "---|" * len(order))
        for task in fit:
            cells = []
            for lr in order:
                losses = rates[lr].get(task, {})
                if "NLL" not in losses or "CRPS" not in losses:
                    cells.append("")
                    continue
                parts = []
                for kind in ("NLL", "CRPS"):
                    bad = sum(r["non_finite_steps"] for r in losses[kind])
                    parts.append(cell(losses[kind]) + (f" ({bad} skipped)" if bad else ""))
                cells.append(" / ".join(parts))
            print(f"| {task} | " + " | ".join(cells) + " |")


def cost() -> None:
    try:
        results = json.load(open("results/cost.json"))
    except FileNotFoundError:
        return
    print("\n| Head | " + " | ".join(NAMES[k] for k in LOSSES) + " |")
    print("|---|---|---|---|---|")
    for head, row in results.items():
        cells = " | ".join(f"{row[k]:.2f} ms" if k in row else "—" for k in LOSSES)
        print(f"| `{head}` | {cells} |")


def main() -> None:
    fit = json.load(open("results/fit.json"))
    fits(fit)
    summary(fit)
    learning_rates(fit)
    cost()


if __name__ == "__main__":
    main()
