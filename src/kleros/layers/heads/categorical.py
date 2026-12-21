"""Categorical distribution head for class labels."""

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from kleros._typing import Noise, Params
from kleros.layers.heads._base import ParamSpec, _no_autocast
from kleros.layers.heads._temperature import _TemperatureHead

__all__ = ["IndependentCategorical"]


class IndependentCategorical(_TemperatureHead):
    r"""Categorical distribution head for class labels.

    Maps the network output to the logits of ``num_categories`` classes for every element
    of the target: multiclass classification with calibrated probabilities. It serves the
    class probabilities and the most probable class.

    Read more in the :ref:`User Guide <heads-categorical>`.

    Parameters
    ----------
    num_categories : int
        Number of classes ``K >= 2``.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one class label per sample.
    temperature : float, default=1.0
        Temperature :math:`T > 0` that divides ``logits``. Usually left at 1 for training
        and set afterwards by :meth:`fit_calibration_` on held-out data.

    Attributes
    ----------
    num_categories : int
        Number of classes.
    input_size : int
        Number of raw features the head expects, ``K * prod(event_shape)``.
    temperature : Tensor of shape ()
        The temperature, a float32 buffer saved in the ``state_dict``.
    logit_scale, logit_bias : Tensor of shape (*event_shape, K)
        Vector scaling of ``logits``, float32 buffers saved in the ``state_dict``; 1 and
        0 until :meth:`fit_calibration_` sets them with ``method="vector"``.

    Raises
    ------
    ValueError
        If ``num_categories < 2``, ``event_shape`` is invalid, or ``temperature`` is not
        finite and positive.

    See Also
    --------
    IndependentBernoulli : Two classes with one logit.

    Notes
    -----
    The target holds class indices ``0, ..., K - 1`` of exact shape
    ``(*batch_shape, *event_shape)``, in any real or integer dtype; other values have
    ``log_prob = -inf``. With :math:`\ell` = ``logits`` (shape ``(*event_shape, K)``,
    ``"logits_softmax"``, no role), :math:`P(y = j) = \operatorname{softmax}(\ell)_j`, and
    ``log_prob`` is ``log_softmax`` (the cross-entropy). Labels have no order, so ``cdf``
    and ``quantiles`` raise ``NotImplementedError``, and ``mean`` and ``stddev`` do not
    exist. The summaries are :meth:`probs`, of shape ``(*batch_shape, *event_shape, K)``,
    and :meth:`mode`, the most probable class as ``int64``; the default is ``probs``.
    Samples are class indices drawn from ``U(0, 1)`` noise through the cumulative
    probabilities, in the compute dtype. ``rsample`` does not exist. ``init_bias_``
    accepts ``probs=`` for ``logits``, e.g. the class frequencies of the training data,
    through the current recalibration.

    ``logits`` is the raw output :math:`\eta` recalibrated, :math:`a_k \eta_k / T + b_k`
    with :math:`T` = ``temperature``, :math:`a` = ``logit_scale`` and :math:`b` =
    ``logit_bias`` (1, 1 and 0 after construction). :meth:`fit_calibration_` fits them
    on held-out data (``calibration_methods`` is ``("temperature", "vector")``):
    temperature scaling [1]_ softens overconfident probabilities (:math:`T > 1`) without
    changing :meth:`mode`; vector scaling [1]_ fits a scale and a bias per class, which
    may change it. ``export_onnx`` freezes them in the graph and records :math:`T` among
    the constructor arguments of its metadata.

    :meth:`~kleros.layers.DistributionHead.kl_divergence` has a closed form between two
    parameter sets of this head, centred so that it stays accurate when they are close.

    :meth:`~kleros.layers.DistributionHead.entropy` is
    :math:`-\sum_k p_k \log p_k`, between 0 and :math:`\log K`.

    References
    ----------
    .. [1] Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration
       of modern neural networks. In Proceedings of the 34th International
       Conference on Machine Learning, 1321-1330. :arxiv:`1706.04599`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentCategorical(num_categories=3)
    >>> proj = torch.nn.Linear(4, head.input_size)
    >>> head.init_bias_(proj, zero_weight=True, probs=torch.tensor([0.2, 0.3, 0.5]))
    >>> # raw is unconstrained; probs applies the softmax
    >>> params = head(proj(torch.randn(2, 4)))
    >>> head.probs(params).detach()
    tensor([[0.2000, 0.3000, 0.5000],
            [0.2000, 0.3000, 0.5000]])
    >>> head.mode(params)
    tensor([2, 2])
    """

    _affine_method = "vector"

    has_kl = True
    has_entropy = True
    _tail_error = (
        "class labels have no order, so there is no tail to average; samples would "
        "average labels too. Use head.probs(p) for the share of each class, or "
        "head.entropy(p) for the spread"
    )

    def __init__(
        self,
        *,
        num_categories: int,
        event_shape: int | Sequence[int] = (),
        temperature: float = 1.0,
    ) -> None:
        if (
            isinstance(num_categories, bool)
            or not isinstance(num_categories, int)
            or (num_categories < 2)
        ):
            raise ValueError(
                f"IndependentCategorical needs an int num_categories >= 2, got {num_categories!r}"
            )
        self.num_categories = num_categories
        super().__init__(event_shape=event_shape, temperature=temperature)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``logits``, of shape ``(*event_shape, num_categories)``.

        The raw layout lists the logits row-major, with the class index varying fastest.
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
        >>> kleros.layers.IndependentCategorical(num_categories=4).param_specs()
        {'logits': ParamSpec(shape=(4,), constraint='logits_softmax', role=None)}
        """
        return {"logits": ParamSpec(self.event_shape + (self.num_categories,), "logits_softmax")}

    def _entropy(self, p: Params) -> Tensor:
        log_probs = torch.log_softmax(p["logits"], -1)
        return -(torch.exp(log_probs) * log_probs).sum(-1)

    def _signature_kwargs(self) -> dict[str, object]:
        return {**super()._signature_kwargs(), "num_categories": self.num_categories}

    def _nll_derivatives(self, logits: Tensor, y: Tensor) -> Callable[[float], tuple[float, float]]:
        target = torch.gather(logits, -1, y.long()[:, None])[:, 0]

        def derivatives(b: float) -> tuple[float, float]:
            # NLL = logsumexp(b l) - b l_y: first derivative E[l] - l_y, second Var[l].
            p = torch.softmax(b * logits, -1)
            m = (p * logits).sum(-1)
            var = (p * (logits - m[:, None]) ** 2).sum(-1)
            return float((m - target).mean()), float(var.mean())

        return derivatives

    def _constructor_kwargs(self) -> dict[str, object]:
        return {
            "event_shape": list(self.event_shape),
            "num_categories": self.num_categories,
            "temperature": float(self.temperature),
        }

    def supported_summaries(self) -> tuple[str, ...]:
        """Return ``("probs", "mode", "entropy")``: labels have no mean or standard deviation.

        Each is a head method, so ``export_onnx(summaries=("probs", "mode"))`` serves them.

        Returns
        -------
        tuple of str
            The summary names.

        See Also
        --------
        DistributionHead.supported_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentCategorical(num_categories=3).supported_summaries()
        ('probs', 'mode', 'entropy')
        """
        return ("probs", "mode") + self._entropy_summary()

    def default_summaries(self) -> tuple[str, ...]:
        """Return ``("probs",)``, the class probabilities.

        ``export_onnx`` serves them by default; add ``"mode"`` for the predicted class.

        Returns
        -------
        tuple of str
            The default summary names.

        See Also
        --------
        DistributionHead.default_summaries : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.IndependentCategorical(num_categories=3).default_summaries()
        ('probs',)
        """
        return ("probs",)

    def default_quantiles(self) -> tuple[float, ...]:
        """Return no quantile levels: labels have no order.

        Asking ``export_onnx`` for quantiles raises ``NotImplementedError``.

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
        >>> kleros.layers.IndependentCategorical(num_categories=3).default_quantiles()
        ()
        """
        return ()

    @_no_autocast
    def probs(self, p: Params) -> Tensor:
        """Compute the class probabilities per element.

        The softmax of the logits, ONNX-safe; a served summary.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape, num_categories)
            Probabilities summing to 1 over the last dim.

        See Also
        --------
        mode : The most probable class.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.IndependentCategorical(num_categories=2)
        >>> head.probs({"logits": torch.zeros(1, 2)})
        tensor([[0.5000, 0.5000]])
        """
        p, _ = self._check_params(p)
        return torch.softmax(p["logits"], -1)

    @_no_autocast
    def mode(self, p: Params) -> Tensor:
        """Return the most probable class per element.

        The ``argmax`` of the logits (the first one on ties), ONNX-safe; a served summary.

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
        >>> head = kleros.layers.IndependentCategorical(num_categories=3)
        >>> head.mode({"logits": torch.tensor([[0.0, 2.0, 1.0]])})
        tensor([1])
        """
        p, _ = self._check_params(p)
        return torch.argmax(p["logits"], -1)

    def _in_support(self, y: Tensor) -> Tensor:
        return (y >= 0) & (y <= self.num_categories - 1) & (y == torch.floor(y))

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        valid = self._in_support(y)
        index = torch.where(valid, y, torch.zeros_like(y)).long()[..., None]
        lp = torch.gather(torch.log_softmax(p["logits"], -1), -1, index)[..., 0]
        return torch.where(valid, lp, torch.full_like(lp, -torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        raise NotImplementedError(
            "IndependentCategorical has no cdf: class labels have no order. Use log_prob, "
            "probs or mode"
        )

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        raise NotImplementedError(
            "IndependentCategorical has no quantiles: class labels have no order. Use probs "
            "or mode, and pass quantiles=() to export_onnx"
        )

    def _safe_value(self, p: Params) -> Tensor:
        return torch.zeros_like(p["logits"][..., 0])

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
        cum = torch.cumsum(torch.softmax(p["logits"], -1), -1)
        index = (cum < noise[..., None]).sum(-1).clamp(max=self.num_categories - 1)
        return index.to(noise.dtype)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Categorical(logits=p["logits"])

    def _kl(self, p: Params, q: Params) -> Tensor:
        log_p = torch.log_softmax(p["logits"], -1)
        log_q = torch.log_softmax(q["logits"], -1)
        return (torch.exp(log_p) * (log_p - log_q)).sum(-1)
