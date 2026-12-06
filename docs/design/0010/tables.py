"""Print the tables of appendix B and C of design 0010 from the result files."""

import json

NAMES = {
    "proposed: spline K=19, CRPS, levels i/20, plain softplus": "**spline, 19 knots, levels i/20, plain softplus (proposed)**",
    "spline K=5, CRPS": "spline, 5 knots",
    "spline K=9, CRPS": "spline, 9 knots",
    "spline K=19, CRPS": "spline, 19 knots",
    "spline K=9, CRPS, no normal reference": "spline, 9 knots, plain softplus",
    "spline K=19, CRPS, no normal reference": "spline, 19 knots, plain softplus",
    "spline K=9, CRPS, levels even in probability": "spline, 9 knots, levels 0.05 to 0.95",
    "spline K=19, CRPS, levels even in probability": "spline, 19 knots, levels i/20",
    "spline K=9, NLL": "spline, 9 knots, trained with the NLL",
    "learned levels P=5, CRPS (as GluonTS)": "learned levels, 5 pieces",
    "learned levels P=9, CRPS (as GluonTS)": "learned levels, 9 pieces",
    "IndependentNormal, NLL": "`IndependentNormal`",
    "IndependentJohnsonSU, NLL": "`IndependentJohnsonSU`",
    "IndependentMixtureNormal(3), NLL": "`IndependentMixtureNormal(3)`",
}
ORDER = list(NAMES)


def main() -> None:
    fit = json.load(open("results/fit.json"))
    for task, models in fit.items():
        print(f"\n**{task}**\n")
        print("| Model | central | extreme | CRPS | NLL | coverage of 90 % | central at 250, 500, 1000 steps |")
        print("|---|---|---|---|---|---|---|")
        for name in ORDER:
            if name not in models:
                continue
            r = models[name]
            g = lambda key, step=2000: r[f"{key}@{step}"]  # noqa: E731
            nll = g("nll")[0]
            print(
                f"| {NAMES[name]} | {g('quantile_error_central')[0]:.3f} ± {g('quantile_error_central')[1]:.3f} "
                f"| {g('quantile_error_extreme')[0]:.3f} | {g('crps')[0]:.4f} "
                f"| {'inf' if nll != nll or nll == float('inf') else f'{nll:.3f}'} | {g('coverage_90')[0]:.3f} "
                f"| {g('quantile_error_central', 250)[0]:.3f}, {g('quantile_error_central', 500)[0]:.3f}, "
                f"{g('quantile_error_central', 1000)[0]:.3f} |"
            )
    try:
        cost = json.load(open("results/cost.json"))
    except FileNotFoundError:
        return
    print("\n| Model | raw size | ONNX nodes | onnxruntime, N = 1 | N = 4096 | eager, N = 1 | N = 4096 |")
    print("|---|---|---|---|---|---|---|")
    for name, r in cost.items():
        name = name.replace("candidate, K=", "spline, knots: ")
        name = name if name.startswith("spline") else f"`{name}`"
        print(
            f"| {name} | {r.get('raw_size', '')} | {r['onnx_nodes']} | {r['onnxruntime_us_n=1']:.0f} µs "
            f"| {r['onnxruntime_us_n=4096'] / 1000:.2f} ms | {r['eager_us_n=1']:.0f} µs "
            f"| {r['eager_us_n=4096'] / 1000:.2f} ms |"
        )


if __name__ == "__main__":
    main()
