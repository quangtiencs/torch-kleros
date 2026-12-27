"""One entry per head: constructor kwargs plus independent references.

``test_contract.py`` runs every SPEC rule against every case here, so a new head is covered by
adding its entry. Each family of heads has its module, which defines ``CASES``; ``_case.py``
holds the ``Case`` record and the references that several families share.

``CASES`` and ``IDS`` hold every family, or only those that the environment variable
``KLEROS_CASES`` names (comma-separated module names): Bazel runs the contract tests of each
family as a target of its own, which reruns when that family's code changes (design 0044).
"""

import importlib
import os
from pathlib import Path

from cases._case import Case, Params, numpy_params, random_params, ref_target

__all__ = [
    "CASES",
    "FAMILIES",
    "IDS",
    "Case",
    "Params",
    "numpy_params",
    "random_params",
    "ref_target",
]

# The modules of this package, one per family, in the order in which each family first
# appears in the old cases.py; CASES joins them in this order, grouped by family.
FAMILIES = (
    "normal",
    "laplace",
    "lognormal",
    "mixture_normal",
    "logistic",
    "gumbel",
    "cauchy",
    "asymmetric_laplace",
    "johnson_su",
    "bernoulli",
    "weibull",
    "levy",
    "loglogistic",
    "dagum",
    "gamma",
    "kumaraswamy",
    "beta",
    "poisson",
    "negative_binomial",
    "categorical",
    "histogram",
    "truncated_normal",
    "censored_normal",
    "mixture_laplace",
    "mixture_logistic",
    "mixture_lognormal",
    "mixture_student_t",
    "hurdle_lognormal",
    "hurdle_gamma",
    "zero_inflated_poisson",
    "zero_inflated_negative_binomial",
    "student_t",
    "student_t_learned_df",
    "multivariate_normal",
    "multivariate_normal_lowrank",
    "multivariate_student_t",
    "gaussian_copula",
    "student_t_copula",
    "mixture_multivariate_normal",
    "dirichlet",
    "vonmises",
    "power_spherical",
    "von_mises_fisher",
    "skew_student_t",
    "wishart",
    "inverse_wishart",
    "right_censored_weibull",
    "right_censored_lognormal",
    "discrete_laplace",
    "zero_one_inflated_beta",
    "regression",
    "classification",
    "ordinal_logistic",
    "binomial",
    "beta_binomial",
    "discretized_logistic",
    "any_order_categorical",
    "stable",
    "tweedie",
    "spline_quantile",
    "rational_quadratic_spline",
)


def load(families: tuple[str, ...] = FAMILIES) -> list[Case]:
    """Return the cases of the given families, in order."""
    return [c for f in families for c in importlib.import_module(f"cases.{f}").CASES]


def __getattr__(name: str) -> object:
    """Build ``CASES`` and ``IDS`` on first use, so that importing one family is cheap."""
    if name not in ("CASES", "IDS"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    selected = os.environ.get("KLEROS_CASES")
    if not selected:
        modules = {p.stem for p in Path(__file__).parent.glob("[!_]*.py")}
        if modules != set(FAMILIES):
            raise RuntimeError(
                f"FAMILIES of cases/__init__.py lists {sorted(set(FAMILIES) - modules)} without "
                f"a module and misses the modules {sorted(modules - set(FAMILIES))}: add each "
                "module of cases/ to FAMILIES, or remove its entry."
            )
    cases = load(tuple(selected.split(",")) if selected else FAMILIES)
    globals().update(CASES=cases, IDS=[c.id for c in cases])
    return globals()[name]
