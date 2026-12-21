"""Beta-binomial distribution head: overdispersed successes out of a known number of trials."""

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec
from kleros.layers.heads.beta import IndependentBeta
from kleros.layers.heads.binomial import check_total_count, in_counts

__all__ = ["IndependentBetaBinomial"]

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
DEFAULT_MAX_TOTAL_COUNT = 1000  # without a constructor total_count


def log_pmf(
    k: Tensor,
    n: Tensor,
    a: Tensor,
    b: Tensor,
    p0: Tensor,
    q0: Tensor,
    rem: Callable[[Tensor], Tensor] = _math.stirling_rem,
) -> Tensor:
    """Return the beta-binomial log mass, centred (design 0003, form C of P2d).

    ``-(a + b) KL(p0 || p~) - (n + 2) KL(p1 || p~)`` with ``p~ = (k + a)/(n + a + b)``,
    ``p0 = a/(a + b)`` and ``p1 = (k + 1)/(n + 2)``, plus logarithms of moderate size and
    Stirling remainders. ``q0 = 1 - p0`` is passed to keep it exact. The table of the cdf
    passes the cheaper remainder ``rem`` of the series (design 0024, Q4).
    """
    phi = _math.phi_ratio
    s0 = a + b
    m = n + s0
    pt, qt = (k + a) / m, (n - k + b) / m
    p1, q1 = (k + 1) / (n + 2), (n - k + 1) / (n + 2)
    kl0 = p0 * phi(pt, p0) + q0 * phi(qt, q0)
    kl1 = p1 * phi(pt, p1) + q1 * phi(qt, q1)
    logs = 0.5 * (
        torch.log(m)
        - torch.log(k + a)
        - torch.log(n - k + b)
        - torch.log(s0)
        + torch.log(a)
        + torch.log(b)
        - torch.log(n + 2)
        + torch.log(k + 1)
        + torch.log(n - k + 1)
    )
    remainder = (
        (rem(k + a) + rem(n - k + b) - rem(m))
        - (rem(a) + rem(b) - rem(s0))
        - (rem(k + 1) + rem(n - k + 1) - rem(n + 2))
    )
    return (
        -s0 * kl0
        - (n + 2) * kl1
        - torch.log(pt)
        - torch.log(qt)
        - torch.log(n + 1)
        + logs
        - LOG_SQRT_2PI
        + remainder
    )


class IndependentBetaBinomial(DistributionHead):
    r"""Beta-binomial distribution head: overdispersed successes out of known trials.

    Maps the network output to the mean success probability and its precision for every
    element of the target, whose number of trials is known. The success probability varies
    between rows of the same input, so the counts spread more than a binomial's: clustered
    patients, a batter's form, a sensor that drifts.

    Read more in the :ref:`User Guide <heads-binomial>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    total_count : float or Tensor of shape event_shape, default=None
        Number of trials of every row. ``None`` means that every call passes it per row,
        ``head(raw, total_count=...)``.
    max_total_count : int, default=None
        Largest number of trials for which the cdf, quantiles and served samples are
        computed; they are NaN above it. ``None`` means the largest ``total_count`` of
        the constructor, or 1000 without one; ``load_state_dict`` derives it again from
        the loaded ``total_count``. A per-row ``total_count`` above a derived bound warns
        in the losses and on export. The cdf and quantiles sum a table of
        ``max_total_count + 1`` masses for every row, so their cost grows with it.
    min_positive : float, default=1e-6
        Floor of ``concentration`` and margin of ``proportion`` from 0 and 1.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects: two per element.
    total_count : Tensor of shape event_shape or None
        The constructor value of the number of trials.
    max_total_count : int
        The bound of the cdf, quantiles and served samples: the constructor value, or
        the one derived from ``total_count``.

    Raises
    ------
    ValueError
        If ``total_count`` is not whole numbers >= 0, or ``max_total_count`` is neither
        ``None`` nor an int >= 1.

    Warns
    -----
    UserWarning
        In the losses and on export, when ``max_total_count`` is derived from the
        constructor ``total_count`` and params have a larger ``total_count``: their cdf
        and quantiles are NaN.

    See Also
    --------
    IndependentBinomial : The limit of infinite ``concentration``; no overdispersion.
    IndependentBeta : The success probability alone, observed as a proportion.

    Notes
    -----
    With :math:`\alpha = \pi c` and :math:`\beta = (1 - \pi) c`, :math:`\pi` =
    ``proportion`` (``"unit_interval"``) and :math:`c` = ``concentration``
    (``"positive_exp"``), the mean-precision parameterisation of
    :class:`IndependentBeta`, the mass of :math:`k` successes out of :math:`n` =
    ``total_count`` trials, a known distribution parameter, is

    .. math::

        P(k) = \binom{n}{k} \frac{B(k + \alpha, n - k + \beta)}{B(\alpha, \beta)}.

    The log mass is written as two centred Bernoulli divergences,
    :math:`-c\,\mathrm{KL}(\pi \,\|\, \tilde p) - (n + 2)\,\mathrm{KL}(p_1 \,\|\, \tilde p)`
    with :math:`\tilde p = (k + \alpha)/(n + c)` and :math:`p_1 = (k + 1)/(n + 2)`, plus
    logarithms of moderate size: its float32 error stays below 2e-5 relative for :math:`n`
    up to :math:`10^7` and :math:`\alpha, \beta` from 0.1 to :math:`10^7`, where sums of
    ``lgamma`` lose up to 3 nats (design 0003, P2d). The mean is :math:`n\pi` and the
    standard deviation :math:`\sqrt{n\pi(1 - \pi)(c + n)/(c + 1)}`. The cdf has no closed
    form: it sums the mass over :math:`0, \dots, n` from a table of ``max_total_count + 1``
    values, which the quantiles count exactly; both are NaN where
    :math:`n` > ``max_total_count``. ``sample`` draws :math:`p` from the beta distribution
    and then a binomial count, for any :math:`n`; served samples use the quantiles.
    ``rsample`` does not exist, and ``to_torch`` raises ``NotImplementedError``: torch has no
    beta-binomial distribution.

    :meth:`~kleros.layers.DistributionHead.crps`, the ranked probability score
    :math:`\sum_{k=0}^{n-1} (F(k) - \mathbf{1}\{y \le k\})^2`, sums the squares
    over the cdf's table, :math:`F` from the cumulative sum from 0 and :math:`1 - F`
    from the one from :math:`n`, so that both tails keep their relative accuracy: within
    3.2e-6 in float32 up to :math:`n = 10^4`. Its cost grows with ``max_total_count``,
    as the cdf's does, and it is NaN where :math:`n` > ``max_total_count``.

    :meth:`~kleros.layers.DistributionHead.entropy`,
    :math:`-\sum_j P(j) \log P(j)`, and
    :meth:`~kleros.layers.DistributionHead.expected_excess`,
    :math:`\sum_j (j - k)^+ P(j)`, sum positive terms over the same table, the log mass
    of the entropy from its centred form; the tail means are those of Rockafellar and
    Uryasev at the integer quantile. All are NaN where :math:`n` > ``max_total_count``.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentBetaBinomial(total_count=20)
    >>> head.input_size
    2
    >>> params = head(torch.zeros(3, head.input_size))
    >>> head.mean(params)
    tensor([10., 10., 10.])
    >>> head.quantiles(params, (0.1, 0.5, 0.9)).shape
    torch.Size([3, 3])
    """

    has_crps = True
    has_entropy = True
    has_cvar = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        total_count: float | Tensor | None = None,
        max_total_count: int | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        check_total_count(type(self).__name__, total_count)
        if max_total_count is not None and (
            isinstance(max_total_count, bool)
            or not isinstance(max_total_count, int)
            or max_total_count < 1
        ):
            raise ValueError(
                f"IndependentBetaBinomial needs max_total_count=None or an int >= 1, got "
                f"{max_total_count!r}"
            )
        self._given_max_total_count = max_total_count
        super().__init__(event_shape=event_shape, min_positive=min_positive)
        self._register_known_default("total_count", total_count)
        self._derive_max_total_count()

    def _derive_max_total_count(self) -> None:
        # A Python int, fixed outside forward: tracing cannot read the buffer's values.
        if self._given_max_total_count is not None:
            self.max_total_count = self._given_max_total_count
            return
        default = getattr(self, "total_count", None)
        largest = None if default is None else float(default.max())
        self.max_total_count = DEFAULT_MAX_TOTAL_COUNT if largest is None else max(1, int(largest))

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._derive_max_total_count()  # the loaded total_count may need a larger table

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs = super()._signature_kwargs()
        default = getattr(self, "total_count", None)
        if default is not None and default.numel():
            values = default.flatten().unique()
            kwargs["total_count"] = float(values[0]) if len(values) == 1 else "per element"
        return kwargs

    def _constructor_kwargs(self) -> dict[str, object]:
        return {**super()._constructor_kwargs(), "max_total_count": self._given_max_total_count}

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``proportion``, ``concentration`` (from raw) and ``total_count`` (known).

        ``proportion`` (``"unit_interval"``) is the mean success probability and
        ``concentration`` (``"positive_exp"``) its precision, as :class:`IndependentBeta`;
        neither has a role. ``total_count`` has ``source="known"``.

        Returns
        -------
        dict of str to ParamSpec
            The three distribution parameters, each of shape ``event_shape``.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> list(kleros.layers.IndependentBetaBinomial(total_count=5).param_specs())
        ['proportion', 'concentration', 'total_count']
        """
        e = self.event_shape
        return {
            "proportion": ParamSpec(e, "unit_interval"),
            "concentration": ParamSpec(e, "positive_exp"),
            "total_count": ParamSpec(e, "real", source="known"),
        }

    # ------------------------------------------------------------------ support and mass

    def _in_support(self, y: Tensor) -> Tensor:
        return torch.isfinite(y) & (y >= 0) & (y == torch.floor(y))

    def _in_support_given(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        return in_counts(y, p["total_count"].to(y.dtype))

    @staticmethod
    def _shapes(p: Params) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        pi, c = p["proportion"], p["concentration"]
        q = 1 - pi
        return pi * c, q * c, pi, q

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        n = p["total_count"]
        a, b, p0, q0 = self._shapes(p)
        valid = in_counts(y, n)
        k = torch.where(valid, y, torch.zeros_like(y))
        lp = log_pmf(k, n, a, b, p0, q0)
        return torch.where(valid, lp, torch.full_like(lp, -torch.inf))

    def _log_masses(
        self, p: Params, rem: Callable[[Tensor], Tensor] = _math._stirling_rem_lanczos
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return the log masses over ``0, ..., M``, ``[..., M + 1]``, ``j`` and ``n``.

        Above ``n`` the log mass is that of ``n``: callers mask ``j > n`` themselves.
        """
        n = p["total_count"]
        a, b, p0, q0 = (t[..., None] for t in self._shapes(p))
        j = torch.arange(self.max_total_count + 1, dtype=n.dtype, device=n.device)
        nn = n[..., None]
        return log_pmf(torch.minimum(j, nn), nn, a, b, p0, q0, rem), j, n

    def _masses(self, p: Params) -> tuple[Tensor, Tensor, Tensor]:
        """Return the masses over ``0, ..., M``, ``[..., M + 1]`` (0 above ``n``), ``j``, ``n``."""
        log_mass, j, n = self._log_masses(p)
        mass = torch.exp(log_mass)
        return torch.where(j <= n[..., None], mass, torch.zeros_like(mass)), j, n

    def _beyond_table(self, n: Tensor, value: Tensor) -> Tensor:
        """Return ``value``, NaN where ``n`` exceeds the table (``max_total_count``)."""
        return torch.where(n > self.max_total_count, torch.full_like(value, math.nan), value)

    def _entropy(self, p: Params) -> Tensor:
        # -sum_j P(j) log P(j) over the table: positive terms, the log mass from its centred
        # form with the full Stirling remainder, not from the log of the rounded mass.
        log_mass, j, n = self._log_masses(p, _math.stirling_rem)
        terms = -torch.exp(log_mass) * log_mass
        terms = torch.where(j <= n[..., None], terms, torch.zeros_like(terms))
        return self._beyond_table(n, terms.sum(-1))

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        # sum_j (j - k)+ P(j) over the table: positive terms, exact for any k.
        mass, j, n = self._masses(p)
        value = (torch.relu(j - k[..., None]) * mass).sum(-1)
        return self._beyond_table(n, value)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        mass, j, n = self._masses(p)
        value = (torch.relu(k[..., None] - j) * mass).sum(-1)
        return self._beyond_table(n, value)

    def _cumulative(self, p: Params) -> tuple[Tensor, Tensor]:
        """Return the cumulative mass over ``0, ..., M``, ``[..., M + 1]``, and ``n``."""
        mass, _, n = self._masses(p)
        return torch.cumsum(mass, -1), n

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # The ranked probability score from the table of the cdf (design 0026): F from the
        # cumulative sum from 0, S = 1 - F from the one from the top, so that each tail keeps
        # its relative accuracy, both divided by the total mass.
        mass, j, n = self._masses(p)
        n = n.to(y.dtype)
        total = mass.sum(-1, keepdim=True)
        cdf = torch.cumsum(mass, -1) / total
        upper = torch.flip(torch.cumsum(torch.flip(mass, (-1,)), -1), (-1,))
        sf = torch.cat([upper[..., 1:], torch.zeros_like(upper[..., :1])], -1) / total
        yc = torch.minimum(torch.maximum(y, torch.zeros_like(y)), n)
        m = torch.floor(yc)[..., None]
        t = (yc[..., None] - m).expand_as(cdf)
        below = torch.where(
            j < m, torch.ones_like(cdf), torch.where(j == m, t, torch.zeros_like(cdf))
        )
        terms = below * cdf * cdf + (1 - below) * sf * sf
        terms = torch.where(j < n[..., None], terms, torch.zeros_like(terms))
        value = terms.sum(-1) + (y - yc).abs()
        return torch.where(n > self.max_total_count, torch.full_like(value, math.nan), value)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        cum, n = self._cumulative(p)
        k = torch.floor(y)
        index = k.clamp(0, self.max_total_count).long()[..., None]
        value = torch.gather(cum, -1, index)[..., 0]
        value = torch.where(k < 0, torch.zeros_like(value), value)
        value = torch.where(k >= n, torch.ones_like(value), value)
        return torch.where(n > self.max_total_count, torch.full_like(value, math.nan), value)

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # Integer support: P(Y < y) = P(Y <= ceil(y) - 1).
        return self._cdf(p, torch.ceil(y) - 1)

    def _mean(self, p: Params) -> Tensor:
        return p["total_count"] * p["proportion"]

    def _stddev(self, p: Params) -> Tensor:
        n, pi, c = p["total_count"], p["proportion"], p["concentration"]
        return torch.sqrt(n * pi * (1 - pi) * (c + n) / (c + 1))

    def _quantile_at(self, p: Params, q: Tensor) -> Tensor:
        cum, n = self._cumulative(p)  # [..., M + 1]
        count = (cum[..., None, :] < q[..., :, None]).sum(-1).to(cum.dtype)  # [..., L]
        value = torch.minimum(count, n[..., None])
        return torch.where(
            n[..., None] > self.max_total_count, torch.full_like(value, math.nan), value
        )

    def _table_warning(self, p: Params) -> list[str]:
        """Warn when a per-row ``total_count`` exceeds the table derived from the default."""
        if self._given_max_total_count is not None or getattr(self, "total_count", None) is None:
            return []
        largest = float(p["total_count"].max())
        if largest <= self.max_total_count:
            return []
        return [
            f"{type(self).__name__} sums its cdf and quantiles over a table of up to "
            f"{self.max_total_count} trials, the total_count of the constructor; params have "
            f"total_count up to {largest:g}, whose cdf and quantiles are NaN. Pass "
            f"max_total_count={math.ceil(largest)} to the constructor."
        ]

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        return self._table_warning(p)

    def _export_warnings(self, p: Params, summaries: Sequence[str]) -> list[str]:
        return self._table_warning(p)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["proportion"]
        return self._quantile_at(p, torch.tensor(levels, dtype=ref.dtype, device=ref.device))

    def _safe_value(self, p: Params) -> Tensor:
        return torch.zeros_like(p["proportion"])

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
        return _math.levels_last(self._quantile_at, p, p["proportion"], noise)

    def _sample_direct(
        self, p: Params, sample_shape: Sequence[int], generator: torch.Generator | None
    ) -> Tensor | None:
        p, _ = self._check_params(p)
        a, b, _, _ = self._shapes(p)
        log_ratio = IndependentBeta._log_gamma(
            a, sample_shape, generator
        ) - IndependentBeta._log_gamma(b, sample_shape, generator)
        prob = torch.sigmoid(log_ratio)
        n = p["total_count"].expand(prob.shape).contiguous()
        return torch.binomial(n, prob.contiguous(), generator=generator)
