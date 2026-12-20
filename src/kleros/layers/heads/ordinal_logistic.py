"""Ordinal logistic (proportional odds) distribution head for ordered classes."""

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec, _no_autocast

__all__ = ["IndependentOrdinalLogistic"]

# Smallest gap between consecutive cutpoints, so that every class keeps a positive mass.
_MIN_GAP = 1e-6


def _log_interval(a: Tensor, b: Tensor) -> Tensor:
    """Return ``log(sigmoid(a) - sigmoid(b))`` for ``a > b``, stable in both tails.

    ``sigmoid(a) - sigmoid(b) = e^b expm1(a - b) / ((1 + e^a)(1 + e^b))``, and its mirror
    ``e^-a expm1(a - b) / ((1 + e^-a)(1 + e^-b))``; the first is used where ``a + b <= 0``,
    so that no exponential overflows (design 0003, P1).
    """
    d = a - b
    big = d > 20
    log_expm1 = torch.where(big, d, torch.log(_math.expm1(torch.where(big, torch.ones_like(d), d))))
    lower = b + log_expm1 - F.softplus(a) - F.softplus(b)
    upper = -a + log_expm1 - F.softplus(-a) - F.softplus(-b)
    return torch.where(a + b > 0, upper, lower)


class IndependentOrdinalLogistic(DistributionHead):
    r"""Ordinal logistic (proportional odds) head for ordered classes.

    Maps the network output to a location on a latent scale that a set of ordered cutpoints,
    shared by all rows, cuts into classes: ratings, severity grades, survey answers. Moving
    the location shifts the mass to higher or lower classes while keeping their order.

    Read more in the :ref:`User Guide <heads-ordinal>`.

    Parameters
    ----------
    num_categories : int
        Number of ordered classes :math:`K \ge 2`, labelled ``0, ..., K - 1``.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one label per sample. Every element has its own
        cutpoints.

    Attributes
    ----------
    num_categories : int
        Number of classes.
    input_size : int
        Number of raw features the head expects: one location per element.
    cutpoints_raw : torch.nn.Parameter of shape (*event_shape, num_categories - 1)
        Unconstrained cutpoints: the first one, then the log-gaps through ``softplus``.

    Raises
    ------
    ValueError
        If ``num_categories`` is not an int >= 2.

    See Also
    --------
    IndependentCategorical : Classes without order.
    IndependentBinomial : Counts of successes, when the classes are counts.

    Notes
    -----
    With :math:`\eta` = ``loc`` and the cutpoints :math:`c_0 < \dots < c_{K-2}`,

    .. math::

        P(y \le k) = \sigma(c_k - \eta), \qquad
        P(y = k) = \sigma(c_k - \eta) - \sigma(c_{k-1} - \eta),

    with :math:`c_{-1} = -\infty` and :math:`c_{K-1} = +\infty` [1]_. ``loc`` comes from raw;
    ``cutpoints`` comes from the head's own parameter, shared by all rows (a distribution
    parameter with ``source="head"``), with :math:`c_0 = \theta_0` and
    :math:`c_k = c_{k-1} + \operatorname{softplus}(\theta_k) + 10^{-6}`; they start at the
    logistic quantiles of equal class shares, or at the training frequencies with
    :meth:`estimate_class_cutpoints_`. The log mass is computed without the difference of
    two sigmoids, which loses 5e-3 nats in float32 and reaches ``-inf`` in the tails; the
    form used stays within 2.4e-6 nats (design 0003, P1). The cdf is
    :math:`\sigma(c_k - \eta)` at the class below ``y``, and the quantile at level
    :math:`q` counts the cutpoints with :math:`c_k - \eta < \operatorname{logit}(q)`: both
    closed form. Summaries :meth:`probs` and :meth:`mode`, and the median class ``p50``;
    ``mean`` and ``stddev`` of class labels are not served, because ordered classes have no
    metric. Labels are not standardised. Samples are quantiles of uniform noise; there is no
    ``rsample``. ``init_bias_(proj, loc=...)`` sets the starting location.

    :meth:`~kleros.layers.DistributionHead.crps` is the ranked probability score [2]_,
    :math:`\sum_{k=0}^{K-2} (F(k) - \mathbf{1}\{y \le k\})^2`, the CRPS of a
    distribution on the labels :math:`0, \dots, K - 1`. Between two labels it
    interpolates linearly and beyond the classes it adds the distance to the nearest
    one, as the integral definition gives. Each square is
    ``exp(-2 softplus(±(c_k - η)))``, within 5.2e-7 relative in float32, and the score
    costs less than the NLL. :class:`~kleros.losses.CRPSLoss` trains the head with it
    in units of one class.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`-\sum_k \pi_k \log \pi_k` of the class log-probabilities, which needs no
    metric. ``expected_excess`` and the conditional values at risk would average class
    labels, which have no metric either, and raise ``NotImplementedError``.

    References
    ----------
    .. [1] McCullagh, P. (1980). Regression models for ordinal data. *Journal of the Royal
       Statistical Society, Series B* 42(2), 109–142.
    .. [2] Epstein, E. S. (1969). A scoring system for probability forecasts of ranked
       categories. *Journal of Applied Meteorology* 8(6), 985–987.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentOrdinalLogistic(num_categories=4)
    >>> head.input_size
    1
    >>> params = head(torch.zeros(2, head.input_size))
    >>> head.probs(params).detach()  # equal shares at the start
    tensor([[0.2500, 0.2500, 0.2500, 0.2500],
            [0.2500, 0.2500, 0.2500, 0.2500]])
    >>> head.quantiles(params, (0.5,)).detach()
    tensor([[1.],
            [1.]])
    """

    has_crps = True
    has_entropy = True
    _tail_error = (
        "ordered classes have no distance between them, so a mean over a tail averages "
        "labels and means nothing; samples would average labels too. Use "
        "head.quantile(p, level) for a tail class, or head.probs(p) for the share of each"
    )

    def __init__(self, *, num_categories: int, event_shape: int | Sequence[int] = ()) -> None:
        if (
            isinstance(num_categories, bool)
            or not isinstance(num_categories, int)
            or num_categories < 2
        ):
            raise ValueError(
                "IndependentOrdinalLogistic needs an int num_categories >= 2, got "
                f"{num_categories!r}"
            )
        self.num_categories = num_categories
        super().__init__(event_shape=event_shape)
        shares = torch.full(self.event_shape + (num_categories,), 1.0 / num_categories)
        self.cutpoints_raw = nn.Parameter(self._raw_from_shares(shares))

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "num_categories": self.num_categories}

    def _constructor_kwargs(self) -> dict[str, object]:
        kwargs = super()._constructor_kwargs()
        kwargs.pop("min_positive", None)
        return {**kwargs, "num_categories": self.num_categories}

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc`` (from raw) and ``cutpoints`` (owned by the head).

        ``loc`` (``event_shape``, ``"real"``, no role) is the latent location of each row.
        ``cutpoints`` (``event_shape + (K - 1,)``) has ``source="head"``: the head's own
        parameter, increasing, the same for every row.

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
        >>> head = kleros.layers.IndependentOrdinalLogistic(num_categories=3)
        >>> head.param_specs()["cutpoints"]
        ParamSpec(shape=(2,), constraint='real', role=None, source='head')
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "real"),
            "cutpoints": ParamSpec(e + (self.num_categories - 1,), "real", source="head"),
        }

    def supported_summaries(self) -> tuple[str, ...]:
        """Return ``("probs", "mode", "entropy")``.

        Ordered classes have no metric, so ``mean`` and ``stddev`` are not served; the
        median class is the quantile ``p50``. The entropy needs no metric.

        Returns
        -------
        tuple of str
            Names of head methods that take ``p``.

        See Also
        --------
        default_summaries : The summaries served by default.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentOrdinalLogistic(num_categories=3).supported_summaries()
        ('probs', 'mode', 'entropy')
        """
        return ("probs", "mode") + self._entropy_summary()

    def default_summaries(self) -> tuple[str, ...]:
        """Return ``("probs",)``, the class probabilities.

        The exporters serve them with the median class of :meth:`default_quantiles`.

        Returns
        -------
        tuple of str
            Names among :meth:`supported_summaries`.

        See Also
        --------
        supported_summaries : All summaries the head can serve.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentOrdinalLogistic(num_categories=3).default_summaries()
        ('probs',)
        """
        return ("probs",)

    def default_quantiles(self) -> tuple[float, ...]:
        """Return ``(0.5,)``: the median class, served as ``p50``.

        Ordered classes have quantiles, unlike the classes of :class:`IndependentCategorical`.

        Returns
        -------
        tuple of float
            Levels in ``(0, 1)``.

        See Also
        --------
        default_summaries : The non-quantile summaries served by default.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentOrdinalLogistic(num_categories=3).default_quantiles()
        (0.5,)
        """
        return (0.5,)

    # ------------------------------------------------------------------ cutpoints

    def _cutpoints(self) -> Tensor:
        theta = self.cutpoints_raw
        gaps = F.softplus(theta[..., 1:]) + _MIN_GAP
        return torch.cat([theta[..., :1], theta[..., :1] + torch.cumsum(gaps, -1)], -1)

    @staticmethod
    def _raw_from_shares(shares: Tensor) -> Tensor:
        """Return the raw cutpoints whose classes have ``shares`` at ``loc = 0``."""
        cum = torch.cumsum(shares.double(), -1)[..., :-1].clamp(1e-12, 1 - 1e-12)
        c = torch.log(cum) - torch.log1p(-cum)
        gaps = (c[..., 1:] - c[..., :-1] - _MIN_GAP).clamp(min=1e-12)
        inverse = gaps + torch.log(-torch.expm1(-gaps))  # inverse softplus
        return torch.cat([c[..., :1], inverse], -1).float()

    @torch.no_grad()
    def estimate_class_cutpoints_(
        self, y: Tensor, mask: Tensor | None = None
    ) -> "IndependentOrdinalLogistic":
        """Set the cutpoints so that ``loc = 0`` gives the class frequencies of ``y``, in place.

        A starting point for training, as ``estimate_target_stats_`` for other heads: with
        the bias of ``proj`` at 0, the head starts at the training class shares. Each class
        count gets 0.5 added, so that a class absent from ``y`` keeps a positive share.

        Parameters
        ----------
        y : Tensor of shape (n, *event_shape)
            Training labels, whole numbers in ``0, ..., K - 1``.
        mask : Tensor of shape (n, *event_shape), dtype=bool, default=None
            ``True`` for the labels to count. ``None`` counts all.

        Returns
        -------
        IndependentOrdinalLogistic
            The head itself.

        Raises
        ------
        ValueError
            If ``y`` has the wrong shape or labels outside ``0, ..., K - 1``.
        TypeError
            If ``mask`` is not a bool tensor.

        See Also
        --------
        probs : The class probabilities the cutpoints give.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentOrdinalLogistic(num_categories=3)
        >>> y = torch.tensor([0.0, 0.0, 1.0, 2.0, 2.0, 2.0])
        >>> params = head.estimate_class_cutpoints_(y)(torch.zeros(1, 1))
        >>> head.probs(params).detach()
        tensor([[0.3333, 0.2000, 0.4667]])
        """
        name = type(self).__name__
        e = self.event_shape
        if y.ndim != 1 + len(e) or tuple(y.shape[1:]) != e:
            raise ValueError(
                f"{name}.estimate_class_cutpoints_ expects y of shape [n, *event_shape] = "
                f"[n, {', '.join(map(str, e))}], got {list(y.shape)}"
            )
        if mask is None:
            mask = torch.ones_like(y, dtype=torch.bool)
        elif mask.dtype != torch.bool:
            raise TypeError(f"mask must be a bool tensor (True = observed), got {mask.dtype}")
        y64, observed = y.double().cpu(), mask.cpu()
        valid = (y64 >= 0) & (y64 <= self.num_categories - 1) & (y64 == torch.floor(y64))
        if bool((observed & ~valid).any()):
            raise ValueError(
                f"{name}.estimate_class_cutpoints_ expects labels 0, ..., "
                f"{self.num_categories - 1}; mask out the others"
            )
        k = torch.arange(self.num_categories, dtype=torch.float64)
        counts = ((y64[..., None] == k) & observed[..., None]).sum(0).double() + 0.5
        shares = counts / counts.sum(-1, keepdim=True)
        self.cutpoints_raw.copy_(self._raw_from_shares(shares).to(self.cutpoints_raw))
        return self

    def _unit_params(self, raw: Tensor) -> Params:
        unit = super()._unit_params(raw)
        batch = raw.shape[:-1]
        c = self._cutpoints().to(raw.dtype)
        unit["cutpoints"] = c.expand(batch + c.shape)
        return unit

    # ------------------------------------------------------------------ mass

    def _class_log_probs(self, p: Params) -> Tensor:
        """``log P(y = k)`` for every class, ``[..., *E, K]``."""
        z = p["cutpoints"] - p["loc"][..., None]  # c_k - loc, [..., K - 1]
        first = -F.softplus(-z[..., :1])
        last = -F.softplus(z[..., -1:])
        middle = _log_interval(z[..., 1:], z[..., :-1])
        return torch.cat([first, middle, last], -1)

    def _entropy(self, p: Params) -> Tensor:
        log_probs = self._class_log_probs(p)
        return -(torch.exp(log_probs) * log_probs).sum(-1)

    def _in_support(self, y: Tensor) -> Tensor:
        return (y >= 0) & (y <= self.num_categories - 1) & (y == torch.floor(y))

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        valid = self._in_support(y)
        index = torch.where(valid, y, torch.zeros_like(y)).long()[..., None]
        lp = torch.gather(self._class_log_probs(p), -1, index)[..., 0]
        return torch.where(valid, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        k = torch.floor(y)
        last = self.num_categories - 1
        index = k.clamp(0, last - 1).long()[..., None]
        z = torch.gather(p["cutpoints"], -1, index)[..., 0] - p["loc"]
        value = torch.exp(-F.softplus(-z))
        value = torch.where(k < 0, torch.zeros_like(value), value)
        return torch.where(k >= last, torch.ones_like(value), value)

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # Integer support: P(Y < y) = P(Y <= ceil(y) - 1).
        return self._cdf(p, torch.ceil(y) - 1)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        # The integral of the step cdf: on [k, k + 1), F(k)^2 below y and (1 - F(k))^2
        # above it; at a label, the ranked probability score. Both squares come from
        # -2 softplus, so a class far in a tail keeps its relative accuracy.
        z = p["cutpoints"] - p["loc"][..., None]
        f_sq = torch.exp(-2 * F.softplus(-z))
        g_sq = torch.exp(-2 * F.softplus(z))
        k = torch.arange(z.shape[-1], dtype=z.dtype, device=z.device)
        below = (y[..., None] - k).clamp(0.0, 1.0)
        last = float(self.num_categories - 1)
        inside = (below * f_sq + (1 - below) * g_sq).sum(-1)
        return inside + F.relu(-y) + F.relu(y - last)

    def _quantile_at(self, p: Params, logit_q: Tensor) -> Tensor:
        """Return the smallest class with ``cdf >= q``, from ``logit(q)`` in a trailing dim."""
        z = p["cutpoints"] - p["loc"][..., None]  # [..., K - 1]
        return (z[..., None, :] < logit_q[..., :, None]).sum(-1).to(z.dtype)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        ref = p["loc"]
        logit = [math.log(q) - math.log1p(-q) for q in levels]
        return self._quantile_at(p, torch.tensor(logit, dtype=ref.dtype, device=ref.device))

    def _safe_value(self, p: Params) -> Tensor:
        return torch.zeros_like(p["loc"])

    @_no_autocast
    def probs(self, p: Params) -> Tensor:
        """Compute the class probabilities per element.

        Each is computed in log space without a difference of sigmoids, then
        exponentiated, so the tails keep their relative accuracy.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape, num_categories)
            Probabilities that sum to 1 on the last dim.

        See Also
        --------
        mode : The most probable class.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentOrdinalLogistic(num_categories=2)
        >>> head.probs(head(torch.full((1, 1), 50.0))).detach().round(decimals=3)
        tensor([[0., 1.]])
        """
        self._check_summary("probs")
        p, _ = self._check_params(p)
        return torch.exp(self._class_log_probs(p))

    @_no_autocast
    def mode(self, p: Params) -> Tensor:
        """Return the most probable class per element as ``int64``.

        It is ``argmax`` of :meth:`probs`.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape), dtype=int64
            Class indices.

        See Also
        --------
        probs : The class probabilities.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentOrdinalLogistic(num_categories=5)
        >>> head.mode(head(torch.full((1, 1), 3.0)))
        tensor([4])
        """
        self._check_summary("mode")
        p, _ = self._check_params(p)
        return torch.argmax(self._class_log_probs(p), -1)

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
        logit = torch.log(noise) - _math.log1p(-noise)
        return _math.levels_last(self._quantile_at, p, p["loc"], logit)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Categorical(logits=self._class_log_probs(p))
