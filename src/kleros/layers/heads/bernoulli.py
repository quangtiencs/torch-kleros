"""Bernoulli distribution head for binary targets."""

import math
from collections.abc import Callable, Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from kleros._math import expm1, log1p, log_ndtr_safe, ndtri_log
from kleros._typing import Noise, Params
from kleros.layers.heads._base import ParamSpec
from kleros.layers.heads._temperature import _TemperatureHead

__all__ = ["IndependentBernoulli"]

# Above this raw value the complementary log-log link saturates: its logit exp(80) = 5.5e34
# is finite in float32 (the cap of "positive_exp").
_CLOGLOG_CAP = 80.0


def _probit_forward(raw: Tensor) -> Tensor:
    # Both logs from the erfc approximation in the far tail: no underflow, ONNX-safe.
    return log_ndtr_safe(raw) - log_ndtr_safe(-raw)


def _probit_inverse(logits: Tensor) -> Tensor:
    return ndtri_log(F.logsigmoid(logits), F.logsigmoid(-logits))


def _cloglog_forward(raw: Tensor) -> Tensor:
    # Below 0: x + log(expm1(u) / u) with u = e^x, a ratio in [1, e - 1] that tends to 1
    # as u underflows; the clamp at -80 keeps u normal and leaves the logit at x, its
    # value to the last digit. Above 0: u + log(1 - e^-u), where expm1(u) would overflow.
    # Each branch takes x through torch.where, not a clamp at 0: a clamp has a zero
    # gradient at its bound, which would drop the derivative of the branch at x = 0.
    zero = torch.zeros_like(raw)
    nonpositive = raw <= 0
    low = torch.where(nonpositive, raw, zero).clamp(min=-_CLOGLOG_CAP)
    u_low = torch.exp(low)
    below = raw + torch.log(expm1(u_low) / u_low)
    u_high = torch.exp(torch.where(nonpositive, zero, raw).clamp(max=_CLOGLOG_CAP))
    above = u_high + log1p(-torch.exp(-u_high))
    return torch.where(nonpositive, below, above)


def _cloglog_inverse(logits: Tensor) -> Tensor:
    # -log(1 - p) = softplus(logits); below -37 in float64, log(softplus(l)) == l.
    return torch.where(logits < -37.0, logits, torch.log(F.softplus(logits.clamp(min=-37.0))))


def _cauchit_forward(raw: Tensor) -> Tensor:
    # Inside [-1, 1] both probabilities lie in [1/4, 3/4]. Beyond, the smaller one is
    # atan(1 / |x|) / pi, never 1/2 - atan(|x|) / pi, which cancels.
    # Each branch takes x through torch.where, not a clamp at |x| = 1, whose zero gradient
    # at the bound would stop training where init_bias_ puts p = 1/4 or 3/4.
    central = raw.abs() <= 1
    angle = torch.atan(torch.where(central, raw, torch.zeros_like(raw))) / math.pi
    inside = torch.log(0.5 + angle) - torch.log(0.5 - angle)
    a = torch.where(central, torch.ones_like(raw), raw.abs())
    tail = torch.log(0.5 + torch.atan(a) / math.pi) - torch.log(torch.atan(1 / a) / math.pi)
    return torch.where(central, inside, torch.sign(raw) * tail)


def _cauchit_inverse(logits: Tensor) -> Tensor:
    # Near 0, p - 1/2 = tanh(l / 2) / 2 avoids cancelling pi / 2; in the tails,
    # s = sigmoid(-|l|) keeps its digits and x = sign(l) cot(pi s).
    central = torch.tan(0.5 * math.pi * torch.tanh(0.5 * logits.clamp(-2.0, 2.0)))
    small = torch.sigmoid(-logits.abs().clamp(min=2.0))
    tail = torch.sign(logits) / torch.tan(math.pi * small)
    return torch.where(logits.abs() <= 2.0, central, tail)


_LINKS = ("logit", "probit", "cloglog", "cauchit")
_LINK_FORWARD: dict[str, Callable[[Tensor], Tensor]] = {
    "probit": _probit_forward,
    "cloglog": _cloglog_forward,
    "cauchit": _cauchit_forward,
}
_LINK_INVERSE: dict[str, Callable[[Tensor], Tensor]] = {
    "probit": _probit_inverse,
    "cloglog": _cloglog_inverse,
    "cauchit": _cauchit_inverse,
}


class IndependentBernoulli(_TemperatureHead):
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
    temperature : float, default=1.0
        Temperature :math:`T > 0` that divides ``logits``, after the link. Usually left at
        1 for training and set afterwards by :meth:`fit_calibration_` on held-out data.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``prod(event_shape)``.
    link : str
        Link function name.
    temperature : Tensor of shape ()
        The temperature, a float32 buffer saved in the ``state_dict``.
    logit_scale, logit_bias : Tensor of shape event_shape
        Platt scaling of ``logits``, float32 buffers saved in the ``state_dict``; 1 and 0
        until :meth:`fit_calibration_` sets them with ``method="platt"``.

    Raises
    ------
    TypeError
        If ``target_loc`` or ``target_scale`` is passed: binary targets are not
        standardised.
    ValueError
        If ``event_shape`` is invalid, ``link`` is unknown, or ``temperature`` is not
        finite and positive.

    See Also
    --------
    IndependentNormal : For real-valued targets.

    Notes
    -----
    The mass function of one element is

    .. math::

        P(y) = p^y (1 - p)^{1 - y}, \quad y \in \{0, 1\}, \qquad
        p = \operatorname{sigmoid}(\ell)

    with :math:`\ell` = ``logits`` (``"logits_sigmoid"``, no role), mapped from
    the raw output :math:`\eta` through ``link`` [3]_ [4]_ and recalibrated:
    :math:`\ell = a \operatorname{logit}(p_\text{link}(\eta)) / T + b`, with
    :math:`T` = ``temperature``, :math:`a` = ``logit_scale`` and :math:`b` =
    ``logit_bias`` (1, 1 and 0 after construction).
    Targets may have any real, integer
    or bool dtype; values other than 0 and 1 have ``log_prob = -inf``.
    ``log_prob`` is ``-binary_cross_entropy_with_logits``, computed with
    ``softplus``. The mean is :math:`p` and the standard deviation
    :math:`\sqrt{p (1 - p)}`, both computed as exponentials of ``-softplus`` so
    that small probabilities keep relative accuracy in ONNX (onnxruntime's sigmoid
    underflows below about -40). The cdf is a step: :math:`1 - p` on
    :math:`[0, 1)`. The quantile is 1 when :math:`q > 1 - p` and 0 otherwise,
    computed by comparing :math:`\ell` with the constant
    :math:`-\operatorname{logit}(q)`. The default summary is ``mean``, without
    quantiles. ``rsample`` does not exist, because the outcome is discrete.
    ``init_bias_`` accepts ``probs=`` for ``logits``, inverted through ``link``
    through the current recalibration.

    Temperature scaling [5]_ maps every predicted probability :math:`p` to
    :math:`\operatorname{sigmoid}(\operatorname{logit}(p) / T)`, the same map for
    every link; Platt scaling to :math:`\operatorname{sigmoid}(a
    \operatorname{logit}(p) + b)`, which also moves the base rate.
    :meth:`fit_calibration_` fits either on held-out data (``calibration_methods`` is
    ``("temperature", "platt")``); ``export_onnx`` freezes both in the graph and records
    :math:`T` among the constructor arguments of its metadata.

    :meth:`~kleros.layers.DistributionHead.crps` is the Brier score [1]_, the
    CRPS of a binary outcome [2]_: :math:`(y - p)^2` on :math:`\{0, 1\}`,
    written as
    :math:`t (1 - p)^2 + (1 - t) p^2 + \max(-y, 0) + \max(y - 1, 0)` with
    :math:`t = \operatorname{clamp}(y, 0, 1)` and both squares from
    ``-2 softplus``. :meth:`~kleros.layers.DistributionHead.kl_divergence` has a
    closed form between two parameter sets of this head, centred so that it stays
    accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.entropy` is the binary entropy
    :math:`-p \log p - (1 - p) \log(1 - p)` from the logits. The excess over :math:`k` is
    :math:`p \max(1 - k, 0) + (1 - p) \max(-k, 0)`, and the conditional values at risk
    follow at the integer quantile: ``upper_cvar`` is :math:`\min(1, p / (1 - \alpha))`.

    References
    ----------
    .. [1] Brier, G. W. (1950). Verification of forecasts expressed in terms of
       probability. Monthly Weather Review, 78(1), 1-3.
    .. [2] Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
       prediction, and estimation. Journal of the American Statistical Association,
       102(477), 359-378. :doi:`10.1198/016214506000001437`
    .. [3] McCullagh, P. and Nelder, J. A. (1989). Generalized Linear Models, 2nd
       edition. Chapman and Hall.
    .. [4] Koenker, R. and Yoon, J. (2009). Parametric links for binary choice
       models: a Fisherian-Bayesian colloquy. Journal of Econometrics, 152(2),
       120-130.
    .. [5] Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration
       of modern neural networks. In Proceedings of the 34th International
       Conference on Machine Learning, 1321-1330. :arxiv:`1706.04599`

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

    _affine_method = "platt"

    has_kl = True
    has_crps = True
    has_entropy = True
    has_cvar = True

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int] = (),
        link: Literal["logit", "probit", "cloglog", "cauchit"] = "logit",
        temperature: float = 1.0,
    ) -> None:
        if link not in _LINKS:
            raise ValueError(
                f"IndependentBernoulli link must be one of {_LINKS}, got {link!r}; "
                "pass 'logit', 'probit', 'cloglog' or 'cauchit'"
            )
        self.link = link
        super().__init__(event_shape=event_shape, temperature=temperature)

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs = super()._signature_kwargs()
        if self.link != "logit":
            kwargs["link"] = self.link
        return kwargs

    def _constructor_kwargs(self) -> dict[str, object]:
        return {
            "event_shape": list(self.event_shape),
            "link": self.link,
            "temperature": float(self.temperature),
        }

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``logits`` (shape ``event_shape``, constraint ``"logits_sigmoid"``).

        ``logits`` has no role, so the head owns no standardisation buffers. Links
        other than ``"logit"`` map raw outputs to ``logits`` in :meth:`forward` and
        invert them in :meth:`init_bias_`.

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
        """
        return {"logits": ParamSpec(self.event_shape, "logits_sigmoid")}

    def _untempered_logits(self, raw: Tensor) -> Tensor:
        logits = super()._untempered_logits(raw)
        if self.link != "logit":
            logits = _LINK_FORWARD[self.link](logits)
        return logits

    def _nll_derivatives(self, logits: Tensor, y: Tensor) -> Callable[[float], tuple[float, float]]:
        def derivatives(b: float) -> tuple[float, float]:
            # NLL = softplus(b l) - y b l: first derivative l (p - y), second l² p (1 - p).
            p, q = torch.sigmoid(b * logits), torch.sigmoid(-b * logits)
            return float((logits * (p - y)).mean()), float((logits**2 * p * q).mean())

        return derivatives

    def _raw_from_init(
        self, name: str, value: Tensor, spec: ParamSpec, *, is_probs: bool
    ) -> Tensor:
        logits = super()._raw_from_init(name, value, spec, is_probs=is_probs)
        if self.link == "logit":
            return logits
        raw = _LINK_INVERSE[self.link](logits)
        if not bool(torch.isfinite(raw).all()):
            what, fix = (
                ("probabilities", "probabilities further from 0 and 1")
                if is_probs
                else ("logits", "logits closer to 0")
            )
            lo, hi = float(value.min()), float(value.max())
            raise ValueError(
                f"link {self.link!r} cannot reach these {what}: it needs {what} whose raw "
                f"value is finite in float64, got values in [{lo:.6g}, {hi:.6g}]; pass {fix}"
            )
        return raw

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

    def _cdf_below(self, p: Params, y: Tensor) -> Tensor:
        # Integer support: P(Y < y) = P(Y <= ceil(y) - 1).
        return self._cdf(p, torch.ceil(y) - 1)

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

    def _entropy(self, p: Params) -> Tensor:
        # -p log p - (1 - p) log(1 - p), with -log p = softplus(-logits).
        logits = p["logits"]
        return torch.sigmoid(logits) * F.softplus(-logits) + torch.sigmoid(-logits) * F.softplus(
            logits
        )

    def _expected_excess(self, p: Params, k: Tensor) -> Tensor:
        logits = p["logits"]
        return torch.sigmoid(logits) * torch.relu(1 - k) + torch.sigmoid(-logits) * torch.relu(-k)

    def _expected_deficit(self, p: Params, k: Tensor) -> Tensor:
        logits = p["logits"]
        return torch.sigmoid(logits) * torch.relu(k - 1) + torch.sigmoid(-logits) * torch.relu(k)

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
