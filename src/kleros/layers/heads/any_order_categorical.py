"""Joint distribution of several class labels, with every conditional of the labels."""

import math
import warnings
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from kleros._typing import Noise, Params
from kleros.layers.heads._base import DistributionHead, ParamSpec, _dtype_of, _no_autocast

__all__ = ["AnyOrderCategorical"]

# log_prob and the training loss feed the conditioner E one-hot inputs of E * (C + 1)
# entries per row; above this many the constructor warns (about 1 MB per row in float32).
ONE_HOT_WARN = 250_000


class AnyOrderCategorical(DistributionHead):
    r"""Joint distribution of several class labels, conditional on any observed ones.

    Models a vector of ``E`` class labels jointly, so that labels that go together (tags
    of one topic, diagnoses with one cause) are predicted together, which
    :class:`IndependentCategorical` cannot do. The head owns a small network, the
    conditioner, that gives the distribution of every label from the network output and
    any subset of the other labels. Trained in random orders, as an any-order
    autoregressive model or a masked diffusion model, the same conditioner predicts
    the missing labels from those observed, in one pass.

    Read more in the :ref:`User Guide <heads-any-order-categorical>`.

    Parameters
    ----------
    event_shape : int or tuple of int
        Number of labels ``E >= 2``, as ``E`` or ``(E,)``. The labels form one random
        vector (``joint_ndims = 1``).
    num_categories : int
        Number of classes ``C >= 2`` of every label.
    hidden_size : int, default=64
        Width ``H`` of the conditioner, and the number of raw features the head expects.

    Attributes
    ----------
    input_size : int
        Number of raw features the head expects, ``hidden_size``.
    joint_ndims : int
        ``1``: :meth:`~DistributionHead.log_prob` and ``nll`` are per vector of labels.
    embedding : torch.nn.Parameter of shape (E * (C + 1), H)
        One vector per label and class, and per label for "not observed", row
        ``i * (C + 1) + c``.
    hidden : torch.nn.Linear
        The conditioner's hidden layer, ``H`` to ``H``.
    output : torch.nn.Linear
        The conditioner's output layer, ``H`` to ``E * C`` logits.

    Raises
    ------
    ValueError
        If ``event_shape`` is not one size ``E >= 2``, or if ``num_categories < 2`` or
        ``hidden_size < 1``, or either is not an int.

    Warns
    -----
    UserWarning
        If ``E**2 * (C + 1)``, the one-hot inputs of the conditioner per row in
        ``log_prob`` and the training loss, exceeds 250,000 (about 1 MB per row in
        float32): many labels, or many classes per label.

    See Also
    --------
    IndependentCategorical : One label, or independent labels; one pass, exact
        marginals, and a closed-form entropy.
    Dirichlet : Shares of a whole rather than labels.

    Notes
    -----
    The raw input is the context :math:`h \in \mathbb{R}^H`, the distribution
    parameter ``context``. For a set :math:`S` of observed labels, the conditioner gives
    the logits of every label :math:`i`,

    .. math::

        u = \operatorname{silu}\Bigl(h + \sum_{j=1}^{E} e_{j,\,t_j}\Bigr), \quad
        v = \operatorname{silu}(W_1 u + b_1), \quad
        p_\theta(y_i = c \mid y_S) = \operatorname{softmax}_c(W_2 v + b_2)_{i,c},

    with :math:`t_j = y_j` for :math:`j \in S` and :math:`t_j = C`, "not observed",
    otherwise; :math:`e` is ``embedding``, :math:`W_1, b_1` ``hidden`` and
    :math:`W_2, b_2` ``output``. The head's distribution is the chain in the order of
    the labels,

    .. math::

        p(y) = \prod_{i=1}^{E} p_\theta(y_i \mid y_1, \dots, y_{i-1}),

    which sums to 1 whatever the weights: :meth:`~DistributionHead.log_prob` is exact
    and costs ``E`` passes of the conditioner, batched in one. ``sample`` and
    ``transform_noise`` draw the labels one after another in the same order, ``E``
    passes in sequence; each inverts the cdf of one label at its uniform noise.

    **Training.** In training mode :meth:`train_nll` is the chain in a random order
    :math:`\sigma`, drawn per row:
    :math:`-\sum_k \log p_\theta(y_{\sigma_k} \mid y_{\sigma_1}, \dots,
    y_{\sigma_{k-1}})`, an unbiased estimate of the negative log likelihood averaged
    over all orders [1]_ [2]_. Every subset of the labels is observed in some step, so
    every conditional is trained; the loss is the order-averaged form of the objective
    of absorbing (masked) discrete diffusion [3]_. With a ``mask`` of
    :class:`~kleros.losses.NLLLoss` the chain runs over the observed labels only, in a
    random order. In eval mode both use the order of the labels, so a validation loss
    is the exact negative log likelihood.

    **Summaries.** :meth:`probs` is one pass with no label observed, and
    :meth:`conditional_probs` one pass given the observed labels. They are the
    conditioner's answers, not sums over the chain: for the first label :meth:`probs`
    is the chain's marginal; for the others it agrees with the chain as far as training
    made the conditionals agree with each other (on data, to the noise of training;
    at random weights, not at all). The joint mode, the marginals of the chain, the
    entropy and the KL divergence have no closed form, the cdf and quantiles do not
    exist (labels have no order), and ``rsample`` does not exist (labels are discrete).
    Every method is ONNX-safe; ``export_onnx`` serves ``probs`` and samples.

    References
    ----------
    .. [1] Uria, B., Murray, I. and Larochelle, H. (2014). A deep and tractable density
       estimator. *ICML*. :arxiv:`1310.1757`
    .. [2] Hoogeboom, E., Gritsenko, A. A., Bastings, J., Poole, B., van den Berg, R.
       and Salimans, T. (2022). Autoregressive diffusion models. *ICLR*.
       :arxiv:`2110.02037`
    .. [3] Ou, J., Nie, S., Xue, K., Zhu, F., Sun, J., Li, Z. and Li, C. (2025). Your
       absorbing discrete diffusion secretly models the conditional distributions of
       clean data. *ICLR*. :arxiv:`2406.03736`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> _ = torch.manual_seed(0)
    >>> head = kleros.layers.AnyOrderCategorical(event_shape=3, num_categories=2)
    >>> head.input_size
    64
    >>> params = head(torch.zeros(4, head.input_size))
    >>> y = torch.tensor([[1.0, 0.0, 1.0]] * 4)
    >>> head.log_prob(params, y).shape
    torch.Size([4])
    >>> head.probs(params).shape
    torch.Size([4, 3, 2])
    >>> observed = torch.tensor([[True, False, False]] * 4)
    >>> head.conditional_probs(params, y, observed)[0, 0]
    tensor([0., 1.], grad_fn=<SelectBackward0>)
    """

    joint_ndims = 1
    _tail_error = (
        "class labels have no order, so there is no tail to average. Use head.probs(p) "
        "or head.conditional_probs(p, y, observed) for the share of each class"
    )

    def __init__(
        self,
        *,
        event_shape: int | Sequence[int],
        num_categories: int,
        hidden_size: int = 64,
    ) -> None:
        shape = (event_shape,) if not isinstance(event_shape, Sequence) else tuple(event_shape)
        if (
            len(shape) != 1
            or isinstance(shape[0], bool)
            or not isinstance(shape[0], int)
            or shape[0] < 2
        ):
            raise ValueError(
                "AnyOrderCategorical models one vector of E >= 2 labels: event_shape must be "
                f"an int E >= 2 or (E,), got {event_shape!r}; for one label use "
                "IndependentCategorical"
            )
        for name, value, least in (
            ("num_categories", num_categories, 2),
            ("hidden_size", hidden_size, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise ValueError(
                    f"AnyOrderCategorical needs an int {name} >= {least}, got {value!r}"
                )
        self.num_categories = num_categories
        self.hidden_size = hidden_size
        one_hot = shape[0] ** 2 * (num_categories + 1)
        if one_hot > ONE_HOT_WARN:
            warnings.warn(
                f"AnyOrderCategorical(event_shape={shape[0]}, num_categories={num_categories}) "
                f"runs its conditioner on E^2 * (C + 1) = {one_hot} one-hot inputs per row "
                f"in log_prob and the training loss, about {one_hot * 4 / 1e6:.1f} MB per row "
                "in float32: use a small batch, or fewer labels or classes per label",
                UserWarning,
                stacklevel=2,
            )
        super().__init__(event_shape=shape)
        e, c, h = shape[0], num_categories, hidden_size
        # Each pre-activation adds E embeddings: their sum has variance about 1.
        self.embedding = nn.Parameter(torch.randn(e * (c + 1), h) / math.sqrt(e))
        self.hidden = nn.Linear(h, h)
        self.output = nn.Linear(h, e * c)

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``context``, of shape ``(hidden_size,)``.

        The context is the network output that the conditioner starts from; it has no
        role, so the head owns no standardisation buffers. The conditioner's weights are
        the head's own parameters, not distribution parameters.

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
        >>> head = kleros.layers.AnyOrderCategorical(event_shape=3, num_categories=2)
        >>> head.param_specs()
        {'context': ParamSpec(shape=(64,), constraint='real', role=None)}
        """
        return {"context": ParamSpec((self.hidden_size,), "real")}

    def _signature_kwargs(self) -> dict[str, object]:
        return {
            **super()._signature_kwargs(),
            "num_categories": self.num_categories,
            "hidden_size": self.hidden_size,
        }

    def _constructor_kwargs(self) -> dict[str, object]:
        return {
            "event_shape": list(self.event_shape),
            "num_categories": self.num_categories,
            "hidden_size": self.hidden_size,
        }

    # ------------------------------------------------------------------ conditioner

    def _hidden_state(self, context: Tensor, tokens: Tensor) -> Tensor:
        """Return the conditioner's last hidden layer, ``[..., H]``, for tokens ``[..., E]``.

        A token is a class index, or ``C`` for a label that is not observed.
        """
        dtype = context.dtype
        c = self.num_categories
        classes = torch.arange(c + 1, dtype=dtype, device=context.device)
        onehot = (tokens[..., None] == classes).to(dtype).flatten(-2)
        u = context + onehot @ self.embedding.to(dtype)
        u = u * torch.sigmoid(u)
        v = nn.functional.linear(u, self.hidden.weight.to(dtype), self.hidden.bias.to(dtype))
        return v * torch.sigmoid(v)

    def _logits(self, context: Tensor, tokens: Tensor) -> Tensor:
        """Return the logits of every label, ``[..., E, C]``."""
        v = self._hidden_state(context, tokens)
        dtype = v.dtype
        out = nn.functional.linear(v, self.output.weight.to(dtype), self.output.bias.to(dtype))
        return out.reshape(out.shape[:-1] + (self.event_shape[0], self.num_categories))

    def _logits_of_own(self, v: Tensor) -> Tensor:
        """Return the logits of label ``i`` from the hidden state of step ``i``, ``[..., E, H]``."""
        e, c, h = self.event_shape[0], self.num_categories, self.hidden_size
        dtype = v.dtype
        weight = self.output.weight.to(dtype).reshape(e, c, h).transpose(-1, -2)  # [E, H, C]
        bias = self.output.bias.to(dtype).reshape(e, c)
        return (v[..., None, :] @ weight)[..., 0, :] + bias

    def _chain(self, context: Tensor, y: Tensor, observed: Tensor, rank: Tensor) -> Tensor:
        """``log p(y_i | the observed labels of lower rank)`` per label, ``[..., E]``.

        Step ``i`` sees the observed labels whose rank is below that of ``i``; all ``E``
        steps run as one batch. Unobserved labels give 0.
        """
        c = self.num_categories
        before = rank[..., None, :] < rank[..., :, None]  # [..., step i, label j]
        visible = observed[..., None, :] & before
        tokens = torch.where(visible, y[..., None, :], torch.full_like(visible, c, dtype=y.dtype))
        v = self._hidden_state(context[..., None, :], tokens)
        log_probs = torch.log_softmax(self._logits_of_own(v), -1)
        classes = torch.arange(c, dtype=y.dtype, device=y.device)
        terms = (log_probs * (y[..., None] == classes).to(log_probs.dtype)).sum(-1)
        return torch.where(observed, terms, torch.zeros_like(terms))

    def _index_rank(self, y: Tensor) -> Tensor:
        return torch.arange(self.event_shape[0], device=y.device).expand(y.shape)

    def _random_rank(self, y: Tensor) -> Tensor:
        return torch.rand(y.shape, device=y.device).argsort(-1).argsort(-1)

    # ------------------------------------------------------------------ density

    def _in_support(self, y: Tensor) -> Tensor:
        return (y >= 0) & (y <= self.num_categories - 1) & (y == torch.floor(y))

    def _safe_value(self, p: Params) -> Tensor:
        context = p["context"]
        return torch.zeros(
            context.shape[:-1] + self.event_shape, dtype=context.dtype, device=context.device
        )

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        valid = self._in_support(y)
        inside = valid.all(-1)
        y_safe = torch.where(valid, y, torch.zeros_like(y))
        everything = torch.ones_like(valid)
        lp = self._chain(p["context"], y_safe, everything, self._index_rank(y)).sum(-1)
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    def _log_prob_observed(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        # The chain over the observed labels: in a random order in training mode, the
        # training objective; in the order of the labels in eval mode (design 0037, D4).
        valid = self._in_support(y) | ~observed
        inside = valid.all(-1)
        y_safe = torch.where(valid & observed, y, torch.zeros_like(y))
        rank = self._random_rank(y) if self.training else self._index_rank(y)
        lp = self._chain(p["context"], y_safe, observed, rank).sum(-1)
        return torch.where(inside, lp, torch.full_like(lp, -torch.inf))

    @_no_autocast
    def train_nll(self, p: Params, y: Tensor) -> Tensor:
        """Compute the training loss per vector: the chain in a random order per row.

        In training mode, ``-sum_k log p(y_k | the labels before k)`` with the labels
        visited in a random order, drawn per row from torch's global generator: an
        unbiased estimate of the negative log likelihood averaged over all orders, which
        trains the conditional of every subset of the labels. In eval mode the order is
        that of the labels, so the loss equals ``-log_prob``.
        :class:`~kleros.losses.NLLLoss` takes it as the term of each vector.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, E)
            Class indices of the labels.

        Returns
        -------
        Tensor of shape batch_shape
            Loss per vector.

        See Also
        --------
        log_prob : The exact log mass, in the order of the labels.
        kleros.losses.NLLLoss : The training loss.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> _ = torch.manual_seed(0)
        >>> head = kleros.layers.AnyOrderCategorical(event_shape=3, num_categories=2)
        >>> params = head(torch.zeros(2, head.input_size))
        >>> y = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        >>> head.train_nll(params, y).shape
        torch.Size([2])
        >>> _ = head.eval()
        >>> torch.equal(head.train_nll(params, y), -head.log_prob(params, y))
        True
        """
        p, batch = self._check_params(p)
        y = self._check_y(y, batch, _dtype_of(p), "train_nll")
        if not self.training:
            return -self.log_prob(p, y)
        return -self._log_prob_observed(p, y, torch.ones_like(y, dtype=torch.bool))

    # ------------------------------------------------------------------ summaries

    def supported_summaries(self) -> tuple[str, ...]:
        """Return ``("probs",)``: labels have no mean, and the joint mode no closed form.

        ``probs`` is a head method, so ``export_onnx(summaries=("probs",))`` serves it.
        :meth:`conditional_probs` needs the observed labels, which a summary does not take.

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
        >>> head = kleros.layers.AnyOrderCategorical(event_shape=3, num_categories=2)
        >>> head.supported_summaries()
        ('probs',)
        """
        return ("probs",)

    def default_summaries(self) -> tuple[str, ...]:
        """Return ``("probs",)``, the class probabilities of each label.

        ``export_onnx`` serves them by default, with no label observed.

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
        >>> head = kleros.layers.AnyOrderCategorical(event_shape=3, num_categories=2)
        >>> head.default_summaries()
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
        >>> head = kleros.layers.AnyOrderCategorical(event_shape=3, num_categories=2)
        >>> head.default_quantiles()
        ()
        """
        return ()

    @_no_autocast
    def probs(self, p: Params) -> Tensor:
        """Compute the class probabilities of each label, with no label observed.

        One pass of the conditioner, ONNX-safe; a served summary. For the first label
        it is the marginal of the head's chain; for the others, the conditioner's
        answer, which agrees with the chain as far as training made the conditionals
        agree (see Notes of the class).

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, E, num_categories)
            Probabilities summing to 1 over the last dim.

        See Also
        --------
        conditional_probs : The same, given observed labels.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.AnyOrderCategorical(event_shape=3, num_categories=2)
        >>> probs = head.probs(head(torch.zeros(4, head.input_size)))
        >>> probs.shape, bool(torch.allclose(probs.sum(-1), torch.ones(4, 3)))
        (torch.Size([4, 3, 2]), True)
        """
        p, _ = self._check_params(p)
        context = p["context"]
        tokens = torch.full(
            context.shape[:-1] + self.event_shape,
            float(self.num_categories),
            dtype=context.dtype,
            device=context.device,
        )
        return torch.softmax(self._logits(context, tokens), -1)

    @_no_autocast
    def conditional_probs(self, p: Params, y: Tensor, observed: Tensor) -> Tensor:
        r"""Compute the class probabilities of each label given the observed ones.

        One pass of the conditioner: :math:`p_\theta(y_i \mid y_S)` for every label
        :math:`i`, with :math:`S` the labels that ``observed`` marks. An observed label
        gets probability 1 on its own value. ONNX-safe, so a module that calls it
        exports; ``export_onnx`` itself serves summaries of the params only.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.
        y : Tensor of shape (*batch_shape, E)
            Class indices of the observed labels; the others are ignored and may be NaN.
        observed : Tensor of shape (*batch_shape, E), dtype=bool
            ``True`` where a label is observed.

        Returns
        -------
        Tensor of shape (*batch_shape, E, num_categories)
            Probabilities summing to 1 over the last dim.

        Raises
        ------
        TypeError
            If ``observed`` is not bool.
        ValueError
            If ``y`` or ``observed`` does not have the shape ``(*batch_shape, E)``,
            or an observed label is not a class index. The last check runs in eager
            mode only: in a compiled or exported graph an observed label outside
            ``0, ..., C - 1`` gives that label a row of zeros and conditions the
            others on no value of it.

        See Also
        --------
        probs : With no label observed.
        sample : Draws the unobserved labels jointly, not one by one.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.AnyOrderCategorical(event_shape=3, num_categories=2)
        >>> params = head(torch.zeros(1, head.input_size))
        >>> y = torch.tensor([[1.0, float("nan"), float("nan")]])
        >>> observed = torch.tensor([[True, False, False]])
        >>> head.conditional_probs(params, y, observed)[0, 0]
        tensor([0., 1.], grad_fn=<SelectBackward0>)
        """
        p, batch = self._check_params(p)
        y = self._check_y(y, batch, _dtype_of(p), "conditional_probs")
        if observed.dtype != torch.bool:
            raise TypeError(
                f"observed must be a bool tensor (True = observed), got {observed.dtype}; "
                "pass observed.bool()"
            )
        if tuple(observed.shape) != tuple(y.shape):
            raise ValueError(
                f"observed must have the shape of y, {list(y.shape)}, got {list(observed.shape)}"
            )
        if not torch.compiler.is_compiling():  # one sync, eager only
            bad = observed & ~self._in_support(y)
            if bool(bad.any()):
                raise ValueError(
                    "conditional_probs needs a class index in 0.."
                    f"{self.num_categories - 1} for every observed label; got "
                    f"{y[bad][:5].tolist()}. Fix y, or set those entries of observed to False"
                )
        c = self.num_categories
        tokens = torch.where(observed, y, torch.full_like(y, float(c)))
        probs = torch.softmax(self._logits(p["context"], tokens), -1)
        classes = torch.arange(c, dtype=y.dtype, device=y.device)
        known = (tokens[..., None] == classes).to(probs.dtype)
        return torch.where(observed[..., None], known, probs)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        raise NotImplementedError(
            "AnyOrderCategorical has no cdf: class labels have no order. Use log_prob, "
            "probs or conditional_probs"
        )

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        raise NotImplementedError(
            "AnyOrderCategorical has no quantiles: class labels have no order. Use probs or "
            "sample, and pass quantiles=() to export_onnx"
        )

    # ------------------------------------------------------------------ sampling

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
        e, c = self.event_shape[0], self.num_categories
        context = p["context"]
        positions = torch.arange(e, device=noise.device)
        y = torch.full_like(noise, float(c))  # every label starts unobserved
        for i in range(e):  # E passes in sequence: label i given the labels before it
            v = self._hidden_state(context, y)
            weight = self.output.weight[i * c : (i + 1) * c].to(v.dtype)
            bias = self.output.bias[i * c : (i + 1) * c].to(v.dtype)
            probs = torch.softmax(nn.functional.linear(v, weight, bias), -1)
            cum = torch.cumsum(probs, -1)
            draw = (cum < noise[..., i : i + 1]).sum(-1).clamp(max=c - 1).to(noise.dtype)
            y = torch.where(positions == i, draw[..., None], y)
        return y
