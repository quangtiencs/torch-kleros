"""Binomial distribution head: successes out of a known number of trials."""

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentBinomial"]

# Bisection steps without a total_count in the constructor: counts up to 2**30 - 1.
DEFAULT_STEPS = 30


def check_total_count(name: str, total_count: float | Tensor | None) -> None:
    """Raise ``ValueError`` unless ``total_count`` is ``None`` or whole numbers >= 0."""
    if total_count is None:
        return
    t = torch.as_tensor(total_count, dtype=torch.float64)
    if not bool(torch.isfinite(t).all()) or not bool(((t >= 0) & (t == torch.floor(t))).all()):
        raise ValueError(
            f"{name} needs total_count as whole numbers >= 0, got {t.flatten()[:4].tolist()}; "
            "pass the number of trials of each element"
        )


def check_steps(steps: object) -> int:
    """Return ``bisection_steps`` as an int >= 1, or raise ``ValueError``."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"bisection_steps must be an int >= 1, got {steps!r}")
    return steps


def prob(x: Tensor) -> Tensor:
    """Return ``sigmoid(x)`` as ``exp(-softplus(-x))``: onnxruntime's ``Sigmoid`` underflows."""
    return torch.exp(-F.softplus(-x))


def in_counts(y: Tensor, n: Tensor) -> Tensor:
    """Whether ``y`` is a whole number in ``[0, n]``."""
    return torch.isfinite(y) & (y >= 0) & (y <= n) & (y == torch.floor(y))


class IndependentBinomial(DistributionHead):
    r"""Binomial distribution head: successes out of a known number of trials.

    Maps the network output to the success probability of a binomial distribution for every
    element of the target, whose number of trials is known: the patients treated, the shots
    taken, the days observed. The number of trials can differ from row to row.

    Read more in the :ref:`User Guide <heads-binomial>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    total_count : float or Tensor of shape event_shape, default=None
        Number of trials of every row. ``None`` means that every call passes it per row,
        ``head(raw, total_count=...)``.
    bisection_steps : int, default=None
        Halvings of the integer bisection of the quantiles; covers counts up to
        ``2**bisection_steps - 1``. ``None`` means just enough for the ``total_count`` of
        the constructor, :math:`\lceil \log_2(n + 1) \rceil` (5 for ``n = 20``), or 30
        without one; ``load_state_dict`` derives them again from the loaded
        ``total_count``. A per-row ``total_count`` above it gets wrong quantiles and
        samples, and warns in the losses and on export. Each step adds a cdf evaluation
        to an exported graph.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects: one logit per element.
    total_count : Tensor of shape event_shape or None
        The constructor value of the number of trials.

    Raises
    ------
    ValueError
        If ``total_count`` is not whole numbers >= 0, or ``bisection_steps < 1``.

    See Also
    --------
    IndependentBetaBinomial : Overdispersed: the success probability varies between trials.
    IndependentBernoulli : One trial.
    IndependentPoisson : Counts without an upper bound.

    Notes
    -----
    The mass of :math:`k` successes out of :math:`n` trials is

    .. math::

        P(k) = \binom{n}{k} p^k (1 - p)^{n - k},

    with :math:`p = \sigma(\text{logits})` and :math:`n` = ``total_count``, a **known**
    distribution parameter: it comes from ``forward(raw, total_count=...)`` or the
    constructor, not from raw, and is in params. The log mass is computed in the centred
    form :math:`\log\frac{x^a y^b}{B(a, b)} - \log p - \log(1 - p) - \log(n + 1)` with
    :math:`a = k + 1`, :math:`b = n - k + 1`, whose float32 error stays below 6e-5 relative
    up to :math:`n = 10^7`; the sum of ``lgamma`` terms loses 2.7 nats there (design 0003,
    P2). Targets that are not whole numbers in :math:`[0, n]` have ``log_prob = -inf``, and
    ``NLLLoss(validate=True)`` reports them. The cdf is the regularised incomplete beta
    function :math:`I_{1 - p}(n - k, k + 1)` (special tier); quantiles bisect it between
    Cantelli brackets and may be off by one where a level sits within 1e-4 of a jump. The
    mean is :math:`np` and the standard deviation :math:`\sqrt{np(1 - p)}`. Labels are not
    standardised. ``rsample`` does not exist. ``init_bias_(proj, probs=...)`` sets the
    starting success probability.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentBinomial(total_count=10)
    >>> head.input_size
    1
    >>> params = head(torch.zeros(4, head.input_size))
    >>> head.mean(params)
    tensor([5., 5., 5., 5.])
    >>> trials = torch.tensor([3.0, 8.0])
    >>> head.log_prob(head(torch.zeros(2, 1), total_count=trials), torch.tensor([3.0, 9.0]))
    tensor([-2.0794,    -inf])
    """

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        total_count: float | Tensor | None = None,
        bisection_steps: int | None = None,
    ) -> None:
        check_total_count(type(self).__name__, total_count)
        self.bisection_steps = None if bisection_steps is None else check_steps(bisection_steps)
        super().__init__(event_shape=event_shape)
        self._register_known_default("total_count", total_count)
        self._derive_steps()

    def _derive_steps(self) -> None:
        # A Python int, fixed outside forward: tracing cannot read the buffer's values.
        default = getattr(self, "total_count", None)
        largest = None if default is None else float(default.max())
        self._derived_steps = (
            DEFAULT_STEPS if largest is None else max(1, math.ceil(math.log2(largest + 1)))
        )

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._derive_steps()  # the loaded total_count may need more steps

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs = super()._signature_kwargs()
        default = getattr(self, "total_count", None)
        if default is not None and default.numel():
            values = default.flatten().unique()
            kwargs["total_count"] = float(values[0]) if len(values) == 1 else "per element"
        return kwargs

    def _constructor_kwargs(self) -> dict[str, object]:
        kwargs = super()._constructor_kwargs()
        kwargs.pop("min_positive", None)
        return {**kwargs, "bisection_steps": self.bisection_steps}

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``logits`` (from raw) and ``total_count`` (known), of shape ``event_shape``.

        ``logits`` is ``"logits_sigmoid"``: the success probability is ``sigmoid(logits)``.
        ``total_count`` has ``source="known"``: it comes from ``forward`` or the
        constructor, not from raw.

        Returns
        -------
        dict of str to ParamSpec
            The two distribution parameters.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentBinomial(total_count=5).param_specs()["total_count"]
        ParamSpec(shape=(), constraint='real', role=None, source='known')
        """
        e = self.event_shape
        return {
            "logits": ParamSpec(e, "logits_sigmoid"),
            "total_count": ParamSpec(e, "real", source="known"),
        }

    # ------------------------------------------------------------------ support

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y >= 0) & (y == torch.floor(y))

    def _in_support_given(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        return in_counts(y, p["total_count"].to(y.dtype))

    # ------------------------------------------------------------------ mass

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        eta, n = p["logits"], p["total_count"]
        valid = in_counts(y, n)
        k = torch.where(valid, y, torch.zeros_like(y))
        log_p, log_q = -F.softplus(-eta), -F.softplus(eta)
        # The centred prefactor needs p and 1 - p as numbers: where one underflows, clamp it
        # and add back the exact difference of the logs. Only there: elsewhere that
        # difference is rounding, which n - k would amplify.
        tiny = torch.finfo(eta.dtype).tiny
        p_raw, q_raw = torch.sigmoid(eta), torch.sigmoid(-eta)
        pc, qc = p_raw.clamp(min=tiny), q_raw.clamp(min=tiny)
        lpc, lqc = torch.log(pc), torch.log(qc)
        fix_p = torch.where(p_raw < tiny, k * (log_p - lpc), torch.zeros_like(k))
        fix_q = torch.where(q_raw < tiny, (n - k) * (log_q - lqc), torch.zeros_like(k))
        lp = (
            _math.log_beta_prefactor(k + 1, n - k + 1, pc, qc)
            - lpc
            - lqc
            - torch.log(n + 1)
            + fix_p
            + fix_q
        )
        return torch.where(valid, lp, torch.full_like(lp, -torch.inf))

    def _cdf_at(self, eta: Tensor, n: Tensor, k: Tensor) -> Tensor:
        """``P(Y <= k)`` for any real ``k``: 0 below 0, 1 from ``n`` on."""
        kk = torch.floor(k)
        inside = (kk >= 0) & (kk < n)
        safe = torch.where(inside, kk, torch.zeros_like(kk))
        a = torch.where(inside, n - safe, torch.ones_like(safe))
        q, p = prob(-eta).expand_as(kk), prob(eta).expand_as(kk)
        value = _math.betainc(a, safe + 1, q, p)
        value = torch.where(kk < 0, torch.zeros_like(value), value)
        return torch.where(kk >= n, torch.ones_like(value), value)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        return self._cdf_at(p["logits"], p["total_count"], y)

    def _mean(self, p: Params) -> Tensor:
        return p["total_count"] * prob(p["logits"])

    def _stddev(self, p: Params) -> Tensor:
        eta = p["logits"]
        return torch.sqrt(p["total_count"] * prob(eta) * prob(-eta))

    def _quantile_at(self, p: Params, q: Tensor) -> Tensor:
        zero = torch.zeros_like(q)
        eta, n = p["logits"][..., None] + zero, p["total_count"][..., None] + zero
        mean = n * prob(eta)
        std = torch.sqrt(n * prob(eta) * prob(-eta))
        lo, hi = _math.count_bracket(mean, std, q)
        hi = torch.minimum(hi, n)
        lo = torch.minimum(lo, hi - 1)
        return _math.integer_bisect(lambda k: self._cdf_at(eta, n, k), lo, hi, q, self._steps())

    def _steps(self) -> int:
        """Return the bisection steps: given, or enough for the constructor total_count."""
        # The bracket (lo, hi] lies in (-1, n]: n + 1 integers, halved at every step.
        return self.bisection_steps if self.bisection_steps is not None else self._derived_steps

    def _steps_warning(self, p: Params) -> list[str]:
        """Warn when a per-row ``total_count`` exceeds what the derived steps cover."""
        if self.bisection_steps is not None or getattr(self, "total_count", None) is None:
            return []
        steps = self._steps()
        largest = float(p["total_count"].max())
        if largest <= 2**steps - 1:
            return []
        need = max(1, math.ceil(math.log2(largest + 1)))
        return [
            f"{type(self).__name__} bisects its quantiles in {steps} steps, enough for the "
            f"total_count of the constructor, up to {2**steps - 1} trials; params have "
            f"total_count up to {largest:g}, whose quantiles would be wrong. Pass "
            f"bisection_steps={need} to the constructor."
        ]

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        return self._steps_warning(p)

    def _export_warnings(self, p: Params, summaries: Sequence[str]) -> list[str]:
        return self._steps_warning(p)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["logits"]
        return self._quantile_at(p, torch.tensor(levels, dtype=ref.dtype, device=ref.device))

    def _safe_value(self, p: Params) -> Tensor:
        return torch.zeros_like(p["logits"])

    # ------------------------------------------------------------------ sampling

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return _math.open_uniform(shape, dtype, device, generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return _math.levels_last(self._quantile_at, p, p["logits"], noise)

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, _ = self._check_params(p)
        shape = tuple(sample_shape) + tuple(p["logits"].shape)
        n = p["total_count"].expand(shape).contiguous()
        prob = torch.sigmoid(p["logits"]).expand(shape).contiguous()
        return torch.binomial(n, prob, generator=generator)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Binomial(total_count=p["total_count"], logits=p["logits"])
