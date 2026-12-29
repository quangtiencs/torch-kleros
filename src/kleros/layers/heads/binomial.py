"""Binomial distribution head: successes out of a known number of trials."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.beta import beta_excess

__all__ = ["IndependentBinomial"]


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


def prob(x: Tensor) -> Tensor:
    """Return ``sigmoid(x)`` as ``exp(-softplus(-x))``: onnxruntime's ``Sigmoid`` underflows."""
    return torch.exp(-F.softplus(-x))


def in_counts(y: Tensor, n: Tensor) -> Tensor:
    """Whether ``y`` is a whole number in ``[0, n]``."""
    return torch.isfinite(y) & (y >= 0) & (y <= n) & (y == torch.floor(y))


# The ranked probability score by Parseval's identity (design 0026): midpoint nodes and
# the Bernstein tail exp(-tail) of the clamp window, by dtype.
_CRPS_NODES = {torch.float32: 24, torch.float64: 40}
_CRPS_TAIL = {torch.float32: 20.0, torch.float64: 37.0}


def binomial_crps(logits: Tensor, n: Tensor, y: Tensor) -> Tensor:
    """Return the ranked probability score of a binomial ``(n, sigmoid(logits))`` at ``y``.

    :func:`kleros._math.parseval_rps` with ``rho^2 = (1 - 4pq sin^2(theta/2))^n``, the
    offset ``np - m = (n - m) p - m q``, exact at both ends of the support, and the
    residual phase ``n arg(q e^(-ip theta) + p e^(iq theta))`` from ``sin(x) - x``.
    """
    threshold = 40.0 if logits.dtype == torch.float64 else 20.0
    log_p = -F.softplus(-logits, threshold=threshold)
    log_q = -F.softplus(logits, threshold=threshold)
    p, q = torch.exp(log_p), torch.exp(log_q)
    a = (4 * torch.exp(log_p + log_q)).clamp(max=1.0)[..., None]
    pp, qq, nn = p[..., None], q[..., None], n[..., None]

    def residual(theta: Tensor) -> Tensor:
        return nn * torch.atan2(
            pp * _math.sin_minus_x(qq * theta) - qq * _math.sin_minus_x(pp * theta),
            qq * torch.cos(pp * theta) + pp * torch.cos(qq * theta),
        )

    return _math.parseval_rps(
        y,
        (n * p).detach(),
        (n * p * q).detach(),
        lambda m: (n - m) * p - m * q,
        lambda s2: (nn / 2) * torch.log1p(-a * s2),
        residual,
        nodes=_CRPS_NODES.get(logits.dtype, 24),
        tail=_CRPS_TAIL.get(logits.dtype, 20.0),
        tail_scale=1 / 3,
        upper=n,
    )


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

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects: one logit per element.
    total_count : Tensor of shape event_shape or None
        The constructor value of the number of trials.

    Raises
    ------
    ValueError
        If ``total_count`` is not whole numbers >= 0.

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
    function :math:`I_{1 - p}(n - k, k + 1)` (special tier). Quantiles are
    :math:`\lceil x \rceil - 1` or :math:`\lceil x \rceil` for the root :math:`x` of
    :math:`G(x) = \Phi^{-1}(q)`, with
    :math:`G(x) = \operatorname{sgn}(x - np) \sqrt{2 n \operatorname{KL}(x / n \,\|\, p)}`,
    since :math:`F(k - 1) \le \Phi(G(k)) \le F(k)` for every integer :math:`k` [1]_: six
    safeguarded Newton steps find :math:`x` and two steps of integer bisection with the
    cdf pick the quantile, for any number of trials (design 0024). Where a level lies
    within the accuracy of the cdf of a jump, the neighbouring count can come out. The
    mean is :math:`np` and the standard deviation :math:`\sqrt{np(1 - p)}`. Labels are not
    standardised. ``rsample`` does not exist. ``init_bias_(proj, probs=...)`` sets the
    starting success probability.

    :meth:`~kleros.layers.DistributionHead.crps`, the ranked probability score
    :math:`\sum_{k=0}^{n-1} (F(k) - \mathbf{1}\{y \le k\})^2`, is an integral of the
    characteristic function :math:`\varphi` by Parseval's identity,
    :math:`\frac{1}{\pi} \int_0^\pi |\varphi(\theta) - e^{i m \theta}|^2 /
    (4 \sin^2(\theta/2)) \, d\theta` for an integer :math:`m`, written as a sum of two
    non-negative terms and integrated by a midpoint rule on a conformal map of the
    circle (24 nodes in float32, 40 in float64), at a cost independent of :math:`n`.
    Its float32 error is below 1.1e-6 up to :math:`n = 100` and grows to 6e-6 at
    :math:`n = 10^4` and 1.2e-4 at :math:`10^7`, relative to the score or to 1e-3
    standard deviations: there the rounding of :math:`np` itself moves the score by as
    much (design 0026).

    :meth:`~kleros.layers.DistributionHead.expected_excess` is, with
    :math:`j = \lfloor k \rfloor + 1 \in [1, n - 1]` and
    :math:`B \sim \mathrm{Beta}(j, n - j)`, :math:`n E[(p - B)^+] + (j - k) P(Y \ge j)`:
    the first term is the integral over :math:`p` of its derivative
    :math:`n P(\mathrm{Bin}(n - 1, p) \ge j)`, the beta excess of :class:`IndependentBeta`;
    it is :math:`np - k` below 0 and 0 from :math:`n` on. The deficit is the same through
    :math:`n - Y \sim \mathrm{Bin}(n, 1 - p)`. The upper conditional value at risk is
    Rockafellar and Uryasev's at the integer quantile; the lower one is
    :math:`(np F'(m - 2) + m(\alpha - F(m - 1)))/\alpha` at the quantile :math:`m`,
    :math:`F'` the cdf of :math:`n - 1` trials, from :math:`y p(y) = np \, p'(y - 1)`
    (design 0045). The entropy is not computed: it has no closed form, and its exact sum
    over :math:`n + 1` values would need a bound on ``total_count`` in the graph
    (``SPEC.md`` §9.17). Against mpmath up to :math:`10^4` trials, at levels from 1e-4
    to 1 - 1e-4: within 1e-11 in float64; in float32 within 3e-4 for the tail means and
    5e-3 for the excess, the largest far in the tails of :math:`10^4` trials, where the
    beta excess loses digits in float32.

    References
    ----------
    .. [1] Zubkov, A. M. and Serov, A. A. (2013). A complete proof of universal
       inequalities for the distribution function of the binomial law. *Theory of
       Probability and Its Applications* 57(3). :arxiv:`1207.3838`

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

    has_crps = True
    has_cvar = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        total_count: float | Tensor | None = None,
    ) -> None:
        check_total_count(type(self).__name__, total_count)
        super().__init__(event_shape=event_shape)
        self._register_known_default("total_count", total_count)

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
        return kwargs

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
        # Both shapes are at least 1: n - k >= 1 for whole n and k < n.
        value = _math.betainc(a, safe + 1, q, p, a_at_least_one=True, b_at_least_one=True)
        value = torch.where(kk < 0, torch.zeros_like(value), value)
        return torch.where(kk >= n, torch.ones_like(value), value)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        return self._cdf_at(p["logits"], p["total_count"], y)

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # Integer support: P(Y < y) = P(Y <= ceil(y) - 1).
        return self._cdf(p, torch.ceil(y) - 1)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        return binomial_crps(p["logits"], p["total_count"].to(y.dtype), y)

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        # With j = floor(k) + 1, 1 <= j <= n - 1: E[(Y - j)+] = n E[(p - B)+],
        # B ~ Beta(j, n - j), the integral over p of its derivative n P(Bin(n - 1, p) >= j)
        # (design 0045); between counts the excess adds (j - k) P(Y >= j).
        eta, n = p["logits"].expand_as(k), p["total_count"].to(k.dtype).expand_as(k)
        s, sc = prob(eta), prob(-eta)
        j = torch.floor(k) + 1
        ok = (j >= 1) & (j <= n - 1)
        ja, jb = torch.where(ok, n - j, torch.ones_like(j)), torch.where(ok, j, torch.ones_like(j))
        whole = torch.where(ok, n * beta_excess(ja, jb, sc, s), torch.zeros_like(k))
        has = (j >= 1) & (j <= n)
        aa = torch.where(has, j, torch.ones_like(j))
        bb = torch.where(has, n - j + 1, torch.ones_like(j))
        above = torch.where(has, _math.betainc(aa, bb, s, sc), torch.zeros_like(k))  # P(Y >= j)
        excess = whole + (j - k) * above
        return torch.where(k < 0, n * s - k, torch.where(k >= n, torch.zeros_like(k), excess))

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        # The mirror: n - Y ~ Bin(n, 1 - p), so with m = floor(k), 1 <= m <= n - 1,
        # E[(m - Y)+] = n E[(1 - p - B)+], B ~ Beta(n - m, m); between counts
        # (k - m) P(Y <= m).
        eta, n = p["logits"].expand_as(k), p["total_count"].to(k.dtype).expand_as(k)
        s, sc = prob(eta), prob(-eta)
        m = torch.floor(k)
        ok = (m >= 1) & (m <= n - 1)
        ma, mb = torch.where(ok, m, torch.ones_like(m)), torch.where(ok, n - m, torch.ones_like(m))
        whole = torch.where(ok, n * beta_excess(ma, mb, s, sc), torch.zeros_like(k))
        has = (m >= 0) & (m <= n - 1)
        aa = torch.where(has, n - m, torch.ones_like(m))
        bb = torch.where(has, m + 1, torch.ones_like(m))
        at_or_below = torch.where(has, _math.betainc(aa, bb, sc, s), torch.ones_like(k))
        deficit = whole + (k - m) * at_or_below
        return torch.where(k < 0, torch.zeros_like(k), torch.where(k >= n, k - n * s, deficit))

    def _tail_means(self, p: Params, levels: list[float], upper: bool) -> Tensor:
        # The upper mean adds positive terms (the default); the lower one is the sum of
        # the counts below the quantile m, from y p(y) = n p p'(y - 1), p' with
        # total_count n - 1 (design 0045): (n p F'(m - 2) + m (level - F(m - 1))) / level.
        if upper:
            return super()._tail_means(p, levels, upper)
        m = self._quantiles(p, levels)
        eta = p["logits"][..., None].expand_as(m)
        n = p["total_count"][..., None].to(m.dtype).expand_as(m)
        level = torch.tensor(levels, dtype=m.dtype, device=m.device)
        below = self._cdf_at(eta, n, m - 1)
        counts = n * prob(eta) * self._cdf_at(eta, n - 1, m - 2)
        return (counts + m * (level - below).clamp(min=0.0)) / level

    def _mean(self, p: Params) -> Tensor:
        return p["total_count"] * prob(p["logits"])

    def _stddev(self, p: Params) -> Tensor:
        eta = p["logits"]
        return torch.sqrt(p["total_count"] * prob(eta) * prob(-eta))

    def _quantile_at(self, p: Params, q: Tensor, z: Tensor | None = None) -> Tensor:
        """Quantiles at levels ``q`` that broadcast against ``p[..., None]`` (design 0024).

        ``z``, the normal quantiles of ``q``, is computed in the graph unless given.
        """
        zero = torch.zeros_like(q)
        eta, n = p["logits"][..., None] + zero, p["total_count"][..., None] + zero
        if z is None:
            z = _math.ndtri(q, 1 - q)
        x = _math.binomial_signed_root(n, eta, z)
        return _math.count_quantile_pick(lambda k: self._cdf_at(eta, n, k), x, q, upper=n)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["logits"]
        q = torch.tensor(levels, dtype=ref.dtype, device=ref.device)
        return self._quantile_at(p, q, _math.normal_quantiles(levels, ref))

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
