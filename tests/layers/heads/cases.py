"""One entry per head: constructor kwargs plus independent references.

``test_contract.py`` runs every SPEC rule against every case here, so a new head is covered by
adding its entry.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.distributions as td
from scipy import stats

import kleros

Params = dict[str, torch.Tensor]


@dataclass(frozen=True)
class Case:
    cls: type[kleros.layers.DistributionHead]
    kwargs: dict[str, object]
    # torch.distributions reference with batch shape [B..., *E] (no Independent).
    reference: Callable[[Params], td.Distribution]
    # scipy cdf and ppf on numpy arrays of the params, elementwise.
    ref_cdf: Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray]
    ref_ppf: Callable[[dict[str, np.ndarray], float], np.ndarray] | None
    closed_form_quantiles: bool
    positive_support: bool = False
    torch_equivalent: bool = True
    discrete: bool = False
    log_target: bool = False  # the head standardises log y (log-normal)
    nominal: bool = False  # labels without order: no cdf, no quantiles
    bounded: bool = False  # low/high hyper-parameters in original units
    # Elements whose float32 results the head documents as accurate (default: all).
    float32_valid: Callable[[dict[str, np.ndarray]], np.ndarray] | None = None
    quantile_tol: float = 1e-5  # |F(Q(q)) - q|: the "erf" tier, or 1e-4 for "special"
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def id(self) -> str:
        args = ",".join(f"{k}={v}" for k, v in self.kwargs.items())
        return f"{self.cls.__name__}({args})"

    def make(self, **overrides: object) -> kleros.layers.DistributionHead:
        return self.cls(**{**self.kwargs, **overrides})


class ScipyReference:
    """A scipy frozen distribution with the torch.distributions methods the tests use.

    For families that torch.distributions lacks; continuous only.
    """

    def __init__(self, frozen) -> None:
        self.frozen = frozen

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(self.frozen.logpdf(y.detach().double().numpy()))

    def sample(self) -> torch.Tensor:
        return torch.as_tensor(self.frozen.rvs(random_state=np.random.default_rng(1)))

    @property
    def mean(self) -> torch.Tensor:
        return torch.as_tensor(self.frozen.mean())

    @property
    def stddev(self) -> torch.Tensor:
        return torch.as_tensor(self.frozen.std())


def _np(p: Params) -> dict[str, np.ndarray]:
    return {k: v.detach().double().numpy() for k, v in p.items()}


def _truncnorm(p, low: float, high: float):
    q = {k: v.detach().double().numpy() if isinstance(v, torch.Tensor) else v for k, v in p.items()}
    a, b = (low - q["loc"]) / q["scale"], (high - q["loc"]) / q["scale"]
    return stats.truncnorm(a, b, q["loc"], q["scale"])


def _truncnorm_mass_ok(low: float, high: float):
    """float32 is accurate when the interval keeps at least 0.1 % of the parent mass."""

    def ok(q: dict[str, np.ndarray]) -> np.ndarray:
        a, b = (low - q["loc"]) / q["scale"], (high - q["loc"]) / q["scale"]
        return (stats.norm.cdf(b) - stats.norm.cdf(a)) >= 1e-3

    return ok


def _mixture_cdf(p: dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    logits = p["logits"]
    w = np.exp(logits - logits.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    return (w * stats.norm.cdf((y[..., None] - p["loc"]) / p["scale"])).sum(-1)


def _mixture_reference(p: Params) -> td.Distribution:
    return td.MixtureSameFamily(td.Categorical(logits=p["logits"]), td.Normal(p["loc"], p["scale"]))


def _cases() -> list[Case]:
    out: list[Case] = []
    for e in ((), (2,), (2, 3)):
        out += [
            Case(
                kleros.layers.IndependentNormal,
                {"event_shape": e},
                lambda p: td.Normal(p["loc"], p["scale"]),
                lambda p, y: stats.norm.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.norm.ppf(q, p["loc"], p["scale"]),
                True,
            ),
            Case(
                kleros.layers.IndependentLaplace,
                {"event_shape": e},
                lambda p: td.Laplace(p["loc"], p["scale"]),
                lambda p, y: stats.laplace.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.laplace.ppf(q, p["loc"], p["scale"]),
                True,
            ),
            Case(
                kleros.layers.IndependentLogNormal,
                {"event_shape": e},
                lambda p: td.LogNormal(p["loc"], p["scale"]),
                lambda p, y: stats.lognorm.cdf(y, p["scale"], scale=np.exp(p["loc"])),
                lambda p, q: stats.lognorm.ppf(q, p["scale"], scale=np.exp(p["loc"])),
                True,
                positive_support=True,
                log_target=True,
            ),
            Case(
                kleros.layers.IndependentMixtureNormal,
                {"event_shape": e, "num_components": 3},
                _mixture_reference,
                _mixture_cdf,
                None,
                False,
            ),
            Case(
                kleros.layers.IndependentLogistic,
                {"event_shape": e},
                lambda p: ScipyReference(stats.logistic(*_np(p).values())),
                lambda p, y: stats.logistic.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.logistic.ppf(q, p["loc"], p["scale"]),
                True,
            ),
            Case(
                kleros.layers.IndependentGumbel,
                {"event_shape": e},
                lambda p: td.Gumbel(p["loc"], p["scale"]),
                lambda p, y: stats.gumbel_r.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.gumbel_r.ppf(q, p["loc"], p["scale"]),
                True,
            ),
            Case(
                kleros.layers.IndependentCauchy,
                {"event_shape": e},
                lambda p: td.Cauchy(p["loc"], p["scale"]),
                lambda p, y: stats.cauchy.cdf(y, p["loc"], p["scale"]),
                lambda p, q: stats.cauchy.ppf(q, p["loc"], p["scale"]),
                True,
            ),
            Case(
                kleros.layers.IndependentAsymmetricLaplace,
                {"event_shape": e},
                lambda p: ScipyReference(
                    stats.laplace_asymmetric(_np(p)["asymmetry"], _np(p)["loc"], _np(p)["scale"])
                ),
                lambda p, y: stats.laplace_asymmetric.cdf(y, p["asymmetry"], p["loc"], p["scale"]),
                lambda p, q: stats.laplace_asymmetric.ppf(q, p["asymmetry"], p["loc"], p["scale"]),
                True,
                torch_equivalent=False,
            ),
            Case(
                kleros.layers.IndependentJohnsonSU,
                {"event_shape": e},
                lambda p: ScipyReference(
                    stats.johnsonsu(
                        _np(p)["skewness"], _np(p)["tailweight"], _np(p)["loc"], _np(p)["scale"]
                    )
                ),
                lambda p, y: stats.johnsonsu.cdf(
                    y, p["skewness"], p["tailweight"], p["loc"], p["scale"]
                ),
                lambda p, q: stats.johnsonsu.ppf(
                    q, p["skewness"], p["tailweight"], p["loc"], p["scale"]
                ),
                True,
                torch_equivalent=False,
            ),
            Case(
                kleros.layers.IndependentBernoulli,
                {"event_shape": e},
                lambda p: td.Bernoulli(logits=p["logits"]),
                lambda p, y: stats.bernoulli.cdf(y, 1 / (1 + np.exp(-p["logits"]))),
                lambda p, q: stats.bernoulli.ppf(q, 1 / (1 + np.exp(-p["logits"]))),
                True,
                discrete=True,
            ),
            Case(
                kleros.layers.IndependentWeibull,
                {"event_shape": e},
                lambda p: td.Weibull(p["scale"], p["concentration"]),
                lambda p, y: stats.weibull_min.cdf(y, p["concentration"], scale=p["scale"]),
                lambda p, q: stats.weibull_min.ppf(q, p["concentration"], scale=p["scale"]),
                True,
                positive_support=True,
            ),
            Case(
                kleros.layers.IndependentGamma,
                {"event_shape": e},
                lambda p: td.Gamma(p["concentration"], 1 / p["scale"]),
                lambda p, y: stats.gamma.cdf(y, p["concentration"], scale=p["scale"]),
                None,
                False,
                positive_support=True,
                quantile_tol=1e-4,
            ),
            Case(
                kleros.layers.IndependentBeta,
                {"event_shape": e},
                lambda p: td.Beta(
                    p["proportion"] * p["concentration"],
                    (1 - p["proportion"]) * p["concentration"],
                ),
                lambda p, y: stats.beta.cdf(
                    y,
                    p["proportion"] * p["concentration"],
                    (1 - p["proportion"]) * p["concentration"],
                ),
                None,
                False,
                positive_support=True,
                quantile_tol=1e-4,
            ),
            Case(
                kleros.layers.IndependentPoisson,
                {"event_shape": e},
                lambda p: td.Poisson(p["rate"]),
                lambda p, y: stats.poisson.cdf(y, p["rate"]),
                lambda p, q: stats.poisson.ppf(q, p["rate"]),
                True,
                discrete=True,
            ),
            Case(
                kleros.layers.IndependentNegativeBinomial,
                {"event_shape": e},
                lambda p: td.NegativeBinomial(
                    total_count=p["concentration"],
                    logits=torch.log(p["rate"]) - torch.log(p["concentration"]),
                ),
                lambda p, y: stats.nbinom.cdf(
                    y, p["concentration"], p["concentration"] / (p["concentration"] + p["rate"])
                ),
                lambda p, q: stats.nbinom.ppf(
                    q, p["concentration"], p["concentration"] / (p["concentration"] + p["rate"])
                ),
                True,
                discrete=True,
            ),
            Case(
                kleros.layers.IndependentCategorical,
                {"event_shape": e, "num_categories": 4},
                lambda p: td.Categorical(logits=p["logits"]),
                None,
                None,
                False,
                discrete=True,
                nominal=True,
            ),
            Case(
                kleros.layers.IndependentTruncatedNormal,
                {"event_shape": e, "low": -1.0, "high": 2.5},
                lambda p: ScipyReference(_truncnorm(p, -1.0, 2.5)),
                lambda p, y: _truncnorm(p, -1.0, 2.5).cdf(y),
                lambda p, q: _truncnorm(p, -1.0, 2.5).ppf(q),
                True,
                torch_equivalent=False,
                bounded=True,
                float32_valid=_truncnorm_mass_ok(-1.0, 2.5),
            ),
            Case(
                kleros.layers.IndependentTruncatedNormal,
                {"event_shape": e, "low": 0.0},
                lambda p: ScipyReference(_truncnorm(p, 0.0, np.inf)),
                lambda p, y: _truncnorm(p, 0.0, np.inf).cdf(y),
                lambda p, q: _truncnorm(p, 0.0, np.inf).ppf(q),
                True,
                torch_equivalent=False,
                bounded=True,
                float32_valid=_truncnorm_mass_ok(0.0, np.inf),
            ),
        ]
        for df in (4.0, 1.5, 0.8):
            out.append(
                Case(
                    kleros.layers.IndependentStudentT,
                    {"event_shape": e, "df": df},
                    lambda p, df=df: td.StudentT(df, p["loc"], p["scale"]),
                    lambda p, y, df=df: stats.t.cdf(y, df, p["loc"], p["scale"]),
                    lambda p, q, df=df: stats.t.ppf(q, df, p["loc"], p["scale"]),
                    True,
                )
            )
    return out


CASES = _cases()
IDS = [c.id for c in CASES]


def random_params(
    head: kleros.layers.DistributionHead,
    batch: tuple[int, ...] = (64,),
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
    spread: float = 1.0,
) -> Params:
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(batch + (head.input_size,), generator=g, dtype=dtype) * spread
    return head(raw)


def ref_target(case: Case, params: Params, seed: int = 1) -> torch.Tensor:
    torch.manual_seed(seed)
    return case.reference(params).sample()


def numpy_params(params: Params) -> dict[str, np.ndarray]:
    return {k: v.detach().double().numpy() for k, v in params.items()}
