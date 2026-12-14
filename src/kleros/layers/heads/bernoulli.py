"""Bernoulli distribution head for binary targets."""

import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec

__all__ = ["IndependentBernoulli"]

_LINKS: dict[str, str] = {
    "logit": "logits_sigmoid",
    "probit": "probit_logits",
    "cloglog": "cloglog_logits",
    "cauchit": "cauchit_logits",
}


class IndependentBernoulli(DistributionHead):
    r"""Bernoulli distribution head for binary targets.

    Maps the network output through a link function (``"logit"`` by default) to the
    logit of ``P(y = 1)`` for every element of the target. It is binary classification
    with a calibrated probability: its NLL is the binary cross-entropy, its CRPS is the
    Brier score, and it serves the probability, its standard deviation and samples.

    Read more in the :ref:`User Guide <heads-bernoulli>`.

    Parameters
    ----------
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    link : {"logit", "probit", "cloglog", "cauchit"}, default="logit"
        Link function mapping the raw network output :math:`\eta` to ``P(y = 1)``:
        ``"logit"`` (:math:`\operatorname{sigmoid}(\eta)`), ``"probit"``
        (:math:`\Phi(\eta)`), ``"cloglog"`` (:math:`1 - \exp(-e^\eta)`) or ``"cauchit"``
        (:math:`\tfrac{1}{2} + \arctan(\eta)/\pi`). The distribution parameter is always
        ``logits`` = :math:`\operatorname{logit}(p)`.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``prod(event_shape)``.
    link : str
        Link function name.

    Raises
    ------
    TypeError
        If ``target_loc`` or ``target_scale`` is passed: binary targets are not
        standardised.
    ValueError
        If ``event_shape`` is invalid or ``link`` is unknown.

    See Also
    --------
    IndependentNormal : For real-valued targets.

    Notes
    -----
    The mass function of one element is

    .. math::

        P(y) = p^y (1 - p)^{1 - y}, \quad y \in \{0, 1\}, \qquad
        p = \operatorname{sigmoid}(\ell)

    with :math:`\ell` = ``logits`` (constraint ``"logits_sigmoid"``, ``"probit_logits"``,
    ``"cloglog_logits"`` or ``"cauchit_logits"`` according to ``link``, no role). Targets
    may have any real, integer or bool dtype; values other than 0 and 1 have
    ``log_prob = -inf``. ``log_prob`` is ``-binary_cross_entropy_with_logits``, computed
    with ``softplus``. The mean is :math:`p` and the standard deviation
    :math:`\sqrt{p (1 - p)}`, both computed as exponentials of ``-softplus`` so that
    small probabilities keep relative accuracy in ONNX (onnxruntime's sigmoid underflows
    below about -40). The cdf is a step: :math:`1 - p` on :math:`[0, 1)`. The quantile is
    1 when :math:`q > 1 - p` and 0 otherwise, computed by comparing :math:`\ell` with the
    constant :math:`-\operatorname{logit}(q)`. The default summary is ``mean``, without
    quantiles. ``rsample`` does not exist, because the outcome is discrete. ``init_bias_``
    accepts ``probs=`` for ``logits``, inverted through ``link``.

    :meth:`~kleros.layers.DistributionHead.crps` is the Brier score,
    :math:`(y - p)^2` on :math:`\{0, 1\}`, written as
    :math:`t (1 - p)^2 + (1 - t) p^2 + \max(-y, 0) + \max(y - 1, 0)` with
    :math:`t = \operatorname{clamp}(y, 0, 1)` and both squares from ``-2 softplus``.
    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentBernoulli(event_shape=1)
    >>> proj = torch.nn.Linear(4, head.input_size)
    >>> head.init_bias_(proj, zero_weight=True, probs=0.2)
    >>> # raw is unconstrained; head(raw) returns logits, and mean gives P(y = 1)
    >>> params = head(proj(torch.randn(3, 4)))
    >>> head.mean(params).detach()
    tensor([[0.2000],
            [0.2000],
            [0.2000]])
    """

    has_kl = True
    has_crps = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        link: Literal["logit", "probit", "cloglog", "cauchit"] = "logit",
    ) -> None:
        if link not in _LINKS:
            raise ValueError(
                f"IndependentBernoulli link must be one of {tuple(_LINKS)}, got {link!r}; "
                "pass 'logit', 'probit', 'cloglog' or 'cauchit'"
            )
        self.link = link
        super().__init__(event_shape=event_shape)

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs = super()._signature_kwargs()
        if self.link != "logit":
            kwargs["link"] = self.link
        return kwargs

    def _constructor_kwargs(self) -> dict[str, object]:
        return {"event_shape": list(self.event_shape), "link": self.link}

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``logits``, of shape ``event_shape``, with the link's constraint.

        ``logits`` has no role, so the head owns no standardisation buffers.

        Returns
        -------
        dict of str to ParamSpec
            The one distribution parameter.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentBernoulli(event_shape=2).param_specs()
        {'logits': ParamSpec(shape=(2,), constraint='logits_sigmoid', role=None)}
        >>> kleros.layers.IndependentBernoulli(event_shape=2, link="probit").param_specs()
        {'logits': ParamSpec(shape=(2,), constraint='probit_logits', role=None)}
        """
        return {"logits": ParamSpec(self.event_shape, _LINKS[self.link])}

    def default_quantiles(self) -> tuple[float, ...]:
        """Return no quantile levels: a binary quantile carries little beyond the mean.

        Pass ``quantiles=`` to ``export_onnx`` to serve them anyway.

        Returns
        -------
        tuple of float
            The empty tuple.

        See Also
        --------
        DistributionHead.default_quantiles : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentBernoulli().default_quantiles()
        ()
        """
        return ()

    def _in_support(self, y: Tensor) -> Tensor:
        return (y == 0) | (y == 1)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        logits = p["logits"]
        lp = torch.where(y == 1, -F.softplus(-logits), -F.softplus(logits))
        return torch.where(self._in_support(y), lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        q0 = torch.exp(-F.softplus(p["logits"]))  # P(y = 0) = 1 - p
        zero, one = torch.zeros_like(q0), torch.ones_like(q0)
        return torch.where(y < 0, zero, torch.where(y < 1, q0, one))

    def _mean(self, p: Params) -> Tensor:
        return torch.exp(-F.softplus(-p["logits"]))

    def _stddev(self, p: Params) -> Tensor:
        logits = p["logits"]
        return torch.exp(-0.5 * (F.softplus(logits) + F.softplus(-logits)))

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        logits = p["logits"][..., None]
        # Q(q) = 1 iff q > 1 - p iff logits > -logit(q).
        thresholds = torch.tensor(
            [math.log1p(-q) - math.log(q) for q in levels],
            dtype=logits.dtype,
            device=logits.device,
        )
        return (logits > thresholds).to(logits.dtype)

    def _safe_value(self, p: Params) -> Tensor:
        return torch.zeros_like(p["logits"])

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return torch.rand(shape, dtype=dtype, device=device, generator=generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        q0 = torch.exp(-F.softplus(p["logits"]))
        return (noise >= q0).to(q0.dtype)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Bernoulli(logits=p["logits"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        lp1, lq1 = F.logsigmoid(p["logits"]), F.logsigmoid(q["logits"])
        lp0, lq0 = F.logsigmoid(-p["logits"]), F.logsigmoid(-q["logits"])
        return torch.exp(lp1) * (lp1 - lq1) + torch.exp(lp0) * (lp0 - lq0)

    def _crps(self, p: Params, y: Tensor) -> Tensor:
        logits = p["logits"]
        # (1 - p)^2 and p^2 from -2 softplus so rare events keep relative accuracy.
        p_sq = torch.exp(-2 * F.softplus(-logits))
        q_sq = torch.exp(-2 * F.softplus(logits))
        t = y.clamp(0.0, 1.0)
        return t * q_sq + (1 - t) * p_sq + F.relu(-y) + F.relu(y - 1)
