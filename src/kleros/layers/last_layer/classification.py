"""Variational Bayesian last layers for classification (design 0002)."""

import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import ParamSpec, _no_autocast
from kleros.layers.heads.categorical import IndependentCategorical
from kleros.layers.last_layer._base import (
    _LastLayerHead,
    check_covariance,
    check_init_scale,
    check_positive,
    factor_kl,
    factor_of,
    quadratic,
    raw_factor,
    singular_range,
)

__all__ = [
    "VariationalDiscriminativeClassificationCategorical",
    "VariationalGenerativeClassificationCategorical",
]

# Floor of the feature noise of the generative head, in feature units.
_NOISE_FLOOR = 1e-6
# Jitter of the estimated class covariances, relative to the mean feature variance.
_DENSITY_JITTER = 1e-4


def _check_num_categories(name: str, num_categories: object) -> int:
    if (
        isinstance(num_categories, bool)
        or not isinstance(num_categories, int)
        or num_categories < 2
    ):
        raise ValueError(f"{name} needs an int num_categories >= 2, got {num_categories!r}")
    return num_categories


def _no_order(name: str, what: str) -> NotImplementedError:
    return NotImplementedError(
        f"{name} has no {what}: class labels have no order. Use log_prob, probs or mode, and "
        "pass quantiles=() to export_onnx"
    )


class VariationalDiscriminativeClassificationCategorical(_LastLayerHead):
    r"""Variational Bayesian last layer for classification, discriminative, Categorical.

    Owns the last linear layer, which maps the features to the logits, and keeps a Gaussian
    posterior over its weights. Training uses a deterministic bound, and the class
    probabilities account for the epistemic uncertainty of the logits, which grows away
    from the training features.

    Read more in the :ref:`User Guide <last-layer>`.

    Parameters
    ----------
    in_features : int
        Number of features of the layer below. ``input_size`` equals it.
    num_categories : int
        Number of classes :math:`K \ge 2`.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one label per sample.
    covariance : {"dense", "diagonal"}, default="dense"
        Posterior covariance of a weight row, shared by all logits: a full Cholesky factor,
        or a diagonal.
    bias : bool, default=True
        Whether the layer has a bias, with a Gaussian posterior like the weights.
    prior_scale : float, default=None
        Standard deviation of the prior of each weight. ``None`` means
        ``1/sqrt(in_features)``, which assumes features of order 1 each.
    bias_prior_scale : float, default=1.0
        Standard deviation of the prior of the bias.
    init_scale : float, default=0.1
        Initial posterior standard deviation, as a fraction of the prior's.

    Attributes
    ----------
    num_categories : int
        Number of classes.
    in_features : int
        Number of features the head expects.
    input_size : int
        Equal to ``in_features``.
    sampling : bool
        Always ``False``: the head never samples its weights.

    Raises
    ------
    ValueError
        If ``in_features`` or ``num_categories`` is invalid, ``covariance`` is unknown, a
        scale is not positive and finite, or ``init_scale`` is not in ``(0, 1]``.

    See Also
    --------
    VariationalGenerativeClassificationCategorical : Exact predictive, one covariance per
        class.
    IndependentCategorical : The same family without epistemic uncertainty.

    Notes
    -----
    The logits are :math:`z_{e,k} = w_{e,k}^\top \tilde\phi` with
    :math:`\tilde\phi = (\phi, 1)`. All rows share the posterior covariance,
    :math:`q(w_{e,k}) = N(m_{e,k}, D_s \tilde L \tilde L^\top D_s)`, so every logit has the
    same variance :math:`v = \|\tilde L^\top (s \odot \tilde\phi)\|^2` and the logits are
    independent. ``logits`` are the means :math:`\bar z` and ``epistemic_scale`` is
    :math:`\sqrt v`. Training minimises ``train_nll``, the Jensen bound [1]_

    .. math::

        -E_q \log \mathrm{softmax}(z)_y \le -\bar z_y + \operatorname{logsumexp}(\bar z)
        + \tfrac12 v,

    plus the centred KL divergence of :meth:`kl`; use :class:`~kleros.losses.ELBOLoss`.
    The predictive :math:`E[\mathrm{softmax}(z)]` has no closed form; ``log_prob`` and
    :meth:`probs` use the mean-field approximation [2]_

    .. math::

        p(y = k \mid x) \approx \mathrm{softmax}\left(\bar z /
        \sqrt{1 + \lambda_K v}\right)_k, \qquad \lambda_K = \frac{\pi}{8}\frac{K}{K - 1},

    which is the probit approximation for :math:`K = 2`. Its mean KL divergence to Monte
    Carlo is 3e-4 to 3e-3 for :math:`K \le 10`, and up to 1e-1 for :math:`K \ge 100` with
    :math:`v \ge 1`, where ``export_onnx`` warns. Samples draw the logits from the
    posterior and then a label, ``eps`` and ``u`` noise, so averaging served draws gives
    the exact predictive. :meth:`mode` is ``argmax`` of the logit means. There is no cdf
    and no quantile (labels have no order) and no ``rsample``. A covariance shared by the
    classes keeps the predictive deterministic and accurate; it gives every class the same
    epistemic width, so the first loss call warns when the classes of a batch are very
    imbalanced (design 0002, D10).

    References
    ----------
    .. [1] Harrison, J., Willes, J. and Snoek, J. (2024). Variational Bayesian last
       layers. :arxiv:`2404.11599`.
    .. [2] Lu, Z., Ie, E. and Sha, F. (2020). Mean-field approximation to Gaussian-softmax
       integral with application to uncertainty estimation. :arxiv:`2006.07584`.

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
    ...     in_features=16, num_categories=3
    ... )
    >>> model = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), head)
    >>> params = model(torch.randn(8, 4))
    >>> head.probs(params).shape
    torch.Size([8, 3])
    >>> loss_fn = kleros.losses.ELBOLoss(head, model, num_train=100)
    >>> loss_fn(params, torch.randint(0, 3, (8,))).shape
    torch.Size([])
    """

    _noise_names = ("eps", "u")
    _cat: IndependentCategorical  # labels, support and sampling; not a submodule

    def __init__(
        self,
        *,
        in_features: int,
        num_categories: int,
        event_shape: int | Sequence[int] = (),
        covariance: str = "dense",
        bias: bool = True,
        prior_scale: float | None = None,
        bias_prior_scale: float = 1.0,
        init_scale: float = 0.1,
    ) -> None:
        name = type(self).__name__
        self.num_categories = _check_num_categories(name, num_categories)
        covariance = check_covariance(name, covariance)
        if not isinstance(bias, bool):
            raise ValueError(f"{name} takes bias=True or False, got {bias!r}")
        super().__init__(in_features=in_features, event_shape=event_shape)
        D, K = self.in_features, self.num_categories
        self._layer_covariance = covariance
        self._layer_bias = bias
        self._layer_prior_scale = (
            1 / math.sqrt(D)
            if prior_scale is None
            else check_positive(name, "prior_scale", prior_scale)
        )
        self._layer_prior_scale_arg = prior_scale
        self._layer_bias_prior_scale = check_positive(name, "bias_prior_scale", bias_prior_scale)
        self._layer_init_scale = check_init_scale(name, init_scale)
        self._lambda = math.pi / 8 * K / (K - 1)
        E = math.prod(self.event_shape)
        weight = torch.empty(E * K, D)
        nn.init.kaiming_uniform_(weight, a=math.sqrt(5))  # as nn.Linear
        self.weight_loc = nn.Parameter(weight.reshape(E, K, D))
        self.bias_loc = nn.Parameter(torch.zeros(E, K)) if bias else None
        n = D + int(bias)
        self.scale_tril_raw = nn.Parameter(raw_factor(1, n, covariance == "dense", init_scale))
        # Labels, support and sampling of the standard Categorical; not a submodule.
        object.__setattr__(
            self, "_cat", IndependentCategorical(num_categories=K, event_shape=event_shape)
        )

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs = {**super()._signature_kwargs(), "num_categories": self.num_categories}
        if self._layer_covariance != "dense":
            kwargs["covariance"] = self._layer_covariance
        if not self._layer_bias:
            kwargs["bias"] = False
        return kwargs

    def _constructor_kwargs(self) -> dict[str, object]:
        kwargs = super()._constructor_kwargs()
        kwargs.pop("min_positive", None)
        return {
            **kwargs,
            "num_categories": self.num_categories,
            "covariance": self._layer_covariance,
            "bias": self._layer_bias,
            "prior_scale": self._layer_prior_scale_arg,
            "bias_prior_scale": self._layer_bias_prior_scale,
            "init_scale": self._layer_init_scale,
        }

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``logits`` (``event_shape + (K,)``) and ``epistemic_scale`` (``event_shape``).

        ``logits`` are the posterior means of the logits; ``epistemic_scale`` is the
        standard deviation of every logit under the posterior. Neither has a role: labels
        are not standardised. There is no raw layout.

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
        >>> head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... )
        >>> head.param_specs()["logits"].shape
        (3,)
        """
        e = self.event_shape
        return {
            "logits": ParamSpec(e + (self.num_categories,), "logits_softmax"),
            "epistemic_scale": ParamSpec(e, "positive"),
        }

    def supported_summaries(self) -> tuple[str, ...]:
        """Return ``("probs", "mode", "epistemic_stddev")``.

        Each is a head method of that name that takes ``p``; the exporters accept them in
        ``summaries=``.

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
        >>> kleros.layers.VariationalDiscriminativeClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).supported_summaries()
        ('probs', 'mode', 'epistemic_stddev')
        """
        return ("probs", "mode", "epistemic_stddev")

    def default_summaries(self) -> tuple[str, ...]:
        """Return ``("probs",)``, the class probabilities.

        These are the outputs of ``export_onnx`` and ``export_pt2`` when ``summaries=None``.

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
        >>> kleros.layers.VariationalDiscriminativeClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).default_summaries()
        ('probs',)
        """
        return ("probs",)

    def default_quantiles(self) -> tuple[float, ...]:
        """Return ``()``: class labels have no order, so there are no quantiles.

        The exporters name each level as SPEC §14 states and serve it next to the summaries.

        Returns
        -------
        tuple of float
            Empty.

        See Also
        --------
        default_summaries : What is served instead.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.VariationalDiscriminativeClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).default_quantiles()
        ()
        """
        return ()

    # ------------------------------------------------------------------ posterior

    def _factor(self) -> Tensor:
        n = self.in_features + int(self._layer_bias)
        return factor_of(self.scale_tril_raw, n, self._layer_covariance == "dense")

    def _unit_params(self, raw: Tensor) -> Params:
        dtype = raw.dtype
        K, D = self.num_categories, self.in_features
        logits = raw @ self.weight_loc.to(dtype).reshape(-1, D).T
        u = raw * self._layer_prior_scale
        if self.bias_loc is not None:
            logits = logits + self.bias_loc.to(dtype).reshape(-1)
            u = torch.cat([u, u.new_full(u.shape[:-1] + (1,), self._layer_bias_prior_scale)], -1)
        q = quadratic(u, self._factor().to(dtype), self._layer_covariance == "dense")[..., 0]
        batch = raw.shape[:-1]
        epi = torch.sqrt(q + torch.finfo(dtype).tiny)
        epi = epi.reshape(batch + (1,) * len(self.event_shape)).expand(batch + self.event_shape)
        return {"logits": logits.reshape(batch + self.event_shape + (K,)), "epistemic_scale": epi}

    def _posterior_kl(self) -> Tensor:
        dtype = torch.promote_types(self.weight_loc.dtype, torch.float32)
        factor = self._factor().to(dtype)
        rows = self.weight_loc.shape[0] * self.weight_loc.shape[1]
        scale = torch.ones(1, rows, dtype=dtype, device=factor.device)
        total = factor_kl(factor, self._layer_covariance == "dense", scale)
        mean = (self.weight_loc.to(dtype) / self._layer_prior_scale).pow(2).sum()
        if self.bias_loc is not None:
            mean = mean + (self.bias_loc.to(dtype) / self._layer_bias_prior_scale).pow(2).sum()
        return total + 0.5 * mean

    def _mean_field_logits(self, p: Params) -> Tensor:
        v = p["epistemic_scale"] ** 2
        return p["logits"] / torch.sqrt(1 + self._lambda * v)[..., None]

    # ------------------------------------------------------------------ summaries

    @_no_autocast
    def probs(self, p: Params) -> Tensor:
        """Compute the predictive class probabilities, mean-field approximation.

        The mean logits are divided by a temperature that grows with their epistemic
        variance, so the probabilities flatten away from the training features.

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
        >>> head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
        ...     in_features=4, num_categories=2
        ... )
        >>> head.probs({"logits": torch.zeros(1, 2), "epistemic_scale": torch.ones(1)})
        tensor([[0.5000, 0.5000]])
        """
        self._check_summary("probs")
        p, _ = self._check_params(p)
        return torch.softmax(self._mean_field_logits(p), -1)

    @_no_autocast
    def mode(self, p: Params) -> Tensor:
        """Return the most probable class, ``argmax`` of the logit means, as ``int64``.

        The mean-field temperature is the same for every class, so it does not change the
        ranking.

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
        >>> head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
        ...     in_features=4, num_categories=2
        ... )
        >>> head.mode({"logits": torch.tensor([[0.0, 1.0]]), "epistemic_scale": torch.ones(1)})
        tensor([1])
        """
        self._check_summary("mode")
        p, _ = self._check_params(p)
        return torch.argmax(p["logits"], -1)

    @_no_autocast
    def epistemic_stddev(self, p: Params) -> Tensor:
        """Return the standard deviation of the logits under the posterior.

        An out-of-distribution score that grows away from the training features. It needs
        enough features: with ``in_features < 64`` it can miss out-of-distribution inputs
        (design 0002, E4), and ``export_onnx`` warns.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            ``epistemic_scale``.

        See Also
        --------
        probs : Its maximum is the other out-of-distribution score.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
        ...     in_features=4, num_categories=2
        ... )
        >>> head.epistemic_stddev(head(torch.zeros(1, 4))).detach()  # bias feature: init_scale
        tensor([0.1000])
        """
        self._check_summary("epistemic_stddev")
        p, _ = self._check_params(p)
        return p["epistemic_scale"]

    # ------------------------------------------------------------------ hooks

    def _in_support(self, y: Tensor) -> Tensor:
        return self._cat._in_support(y)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        return self._cat._log_prob({"logits": self._mean_field_logits(p)}, y)

    def _train_nll(self, p: Params, y: Tensor) -> Tensor:
        return -self._cat._log_prob({"logits": p["logits"]}, y) + 0.5 * p["epistemic_scale"] ** 2

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        raise _no_order(type(self).__name__, "cdf")

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        raise _no_order(type(self).__name__, "quantiles")

    def _safe_value(self, p: Params) -> Tensor:
        return torch.zeros_like(p["epistemic_scale"])

    def _noise_tail(self, part: str) -> tuple[int, ...]:
        return self.event_shape + (self.num_categories,) if part == "eps" else self.event_shape

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        eps = torch.randn(
            shape + (self.num_categories,), dtype=dtype, device=device, generator=generator
        )
        u = torch.rand(shape, dtype=dtype, device=device, generator=generator)
        return {"eps": eps, "u": u}

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, dict)
        z = p["logits"] + p["epistemic_scale"][..., None] * noise["eps"]
        return self._cat._transform_noise({"logits": z}, noise["u"])

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Categorical(logits=self._mean_field_logits(p))

    # ------------------------------------------------------------------ checks (D10)

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        messages: list[str] = []
        if bool(observed.any()):
            # W1: ||s * phi~|| from the logit scale and the singular values of L~.
            epi = p["epistemic_scale"][observed]
            lo, hi = singular_range(
                self._factor().detach().to(epi.dtype), self._layer_covariance == "dense"
            )
            messages += self._prior_spread_message(epi / hi, epi / lo)
            # W4: a shared covariance gives rare classes the same epistemic width.
            labels = y[observed & self._cat._in_support(y)].long()
            K = self.num_categories
            counts = torch.bincount(labels.flatten(), minlength=K)
            present = counts[counts > 0]
            if labels.numel() >= 10 * K and int(present.max()) >= 20 * int(present.min()):
                messages.append(
                    f"{self._call_repr()}: the most frequent class of this batch is "
                    f"{int(present.max()) / int(present.min()):.0f} times as frequent as the "
                    "rarest; the shared covariance gives every class the same epistemic "
                    "width, so rare classes look more certain than they are. Use "
                    "VariationalGenerativeClassificationCategorical, which has one "
                    "covariance per class, or rebalance the batches (design 0002, D10)"
                )
        return messages

    def _export_warnings(self, p: Params, summaries: Sequence[str]) -> list[str]:
        messages = []
        v = p["epistemic_scale"].detach() ** 2
        if "probs" in summaries and self.num_categories >= 100 and float(v.median()) >= 1:
            messages.append(
                f"{self._call_repr()}: with {self.num_categories} classes and a logit "
                f"variance of {float(v.median()):.3g} on the example inputs, the mean-field "
                "probs are approximate (mean KL up to 0.1, design 0002, P4b); export with "
                "noise_input=True and average the one-hot draws for exact probabilities"
            )
        if "epistemic_stddev" in summaries and self.in_features < 64:
            messages.append(
                f"{self._call_repr()}: with in_features={self.in_features} < 64 the "
                "epistemic score can miss out-of-distribution inputs (design 0002, E4: "
                "AUROC 0.45 at 16 features); serve the maximum of probs instead, or use more "
                "features"
            )
        return messages


class VariationalGenerativeClassificationCategorical(_LastLayerHead):
    r"""Variational Bayesian last layer for classification, generative, Categorical.

    Models the features of each class as a Gaussian, with a posterior over the class
    means, and classifies by Bayes' rule. The class probabilities are exact under the
    posterior, and fall for features that are near no class mean or near two of them. A
    density of the features can be fitted after training and served as an
    out-of-distribution score.

    Read more in the :ref:`User Guide <last-layer>`.

    Parameters
    ----------
    in_features : int
        Number of features of the layer below. ``input_size`` equals it.
    num_categories : int
        Number of classes :math:`K \ge 2`.
    class_probs : Tensor of shape (num_categories,), default=None
        Fixed class prior :math:`\pi`, for example the class frequencies of the training
        data. ``None`` means uniform.
    prior_scale : float, default=1.0
        Standard deviation of the prior of each coordinate of a class mean, in feature
        units.
    init_scale : float, default=0.1
        Initial posterior standard deviation of the class means, as a fraction of the
        prior's.

    Attributes
    ----------
    num_categories : int
        Number of classes.
    in_features : int
        Number of features the head expects.
    density_estimated : bool
        Whether :meth:`estimate_feature_density_` has run, so that
        :meth:`feature_log_density` can be served.
    sampling : bool
        Always ``False``: the head never samples its weights.

    Raises
    ------
    ValueError
        If ``in_features`` or ``num_categories`` is invalid, ``class_probs`` is not a
        probability vector of shape ``(num_categories,)``, or a scale is invalid.

    See Also
    --------
    VariationalDiscriminativeClassificationCategorical : Linear logits, approximate
        predictive.
    IndependentCategorical : The same family without epistemic uncertainty.

    Notes
    -----
    The model is :math:`y \sim \mathrm{Categorical}(\pi)` and
    :math:`\phi \mid y = k \sim N(\mu_k, \Sigma)` with a diagonal :math:`\Sigma` (a point
    estimate) shared by the classes, the prior :math:`\mu_k \sim N(0, s^2 I)` and the
    posterior :math:`q(\mu_k) = N(m_k, S_k)` with a diagonal :math:`S_k`. Integrating the
    means out gives the ``logits``

    .. math::

        \log p(\phi, y = k) = \log \pi_k + \log N(\phi \mid m_k, \Sigma + S_k),

    so ``log_prob`` and :meth:`probs` are ``softmax(logits)``, exact under the posterior.
    Training is conditional: ``train_nll`` is the Jensen bound [1]_

    .. math::

        -E_q \log p(y \mid \phi, \mu) \le -\log \pi_y - \log N(\phi \mid m_y, \Sigma)
        + \tfrac12 \sum_d S_{yd}/\Sigma_d + \operatorname{logsumexp}(\text{logits}),

    whose first terms form ``bound_logits``, plus the centred KL divergence of :meth:`kl`;
    use :class:`~kleros.losses.ELBOLoss`. Conditional training does not fit the features'
    density: ``logsumexp(logits)`` can rank out-of-distribution features as more likely
    than the data (design 0002, E2), so it is not served. Instead,
    :meth:`estimate_feature_density_` fits class means and full covariances to the
    features by maximum likelihood after training, as deep deterministic uncertainty
    [2]_, and the summary :meth:`feature_log_density` serves their mixture density,
    computed in ``eval`` mode with matrix products only. The per-sample cost of the
    density is :math:`O(K D^2)` and its buffers hold :math:`K D^2` floats. The
    log densities are computed directly from :math:`\phi - m_k`, without the expanded
    form, which loses accuracy when the features share an offset. There is no cdf, no
    quantile and no ``rsample``; samples are labels drawn from ``probs``.

    References
    ----------
    .. [1] Harrison, J., Willes, J. and Snoek, J. (2024). Variational Bayesian last
       layers. :arxiv:`2404.11599`.
    .. [2] Mukhoti, J., Kirsch, A., van Amersfoort, J., Torr, P. H. S. and Gal, Y. (2023).
       Deep deterministic uncertainty: a new simple baseline. :arxiv:`2102.11582`.

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.VariationalGenerativeClassificationCategorical(
    ...     in_features=8, num_categories=3
    ... )
    >>> backbone = nn.Sequential(nn.Linear(4, 8), nn.SiLU())
    >>> model = nn.Sequential(backbone, head)
    >>> x, y = torch.randn(30, 4), torch.arange(30) % 3
    >>> head.probs(model(x)).shape
    torch.Size([30, 3])
    >>> with torch.no_grad():
    ...     head.estimate_feature_density_([(backbone(x), y)])
    VariationalGenerativeClassificationCategorical(in_features=8, num_categories=3)
    >>> head.feature_log_density(model.eval()(x)).shape
    torch.Size([30])
    """

    _cat: IndependentCategorical  # labels, support and sampling; not a submodule
    class_log_prior: Tensor

    def __init__(
        self,
        *,
        in_features: int,
        num_categories: int,
        class_probs: Tensor | Sequence[float] | None = None,
        prior_scale: float = 1.0,
        init_scale: float = 0.1,
    ) -> None:
        name = type(self).__name__
        self.num_categories = _check_num_categories(name, num_categories)
        super().__init__(in_features=in_features)
        D, K = self.in_features, self.num_categories
        self._layer_prior_scale = check_positive(name, "prior_scale", prior_scale)
        self._layer_init_scale = check_init_scale(name, init_scale)
        self.register_buffer("class_log_prior", self._log_prior(class_probs))
        self.class_loc = nn.Parameter(0.1 * self._layer_prior_scale * torch.randn(K, D))
        self.class_scale_raw = nn.Parameter(raw_factor(K, D, False, init_scale))
        start = float(_math.inverse_softplus(torch.tensor(1.0 - _NOISE_FLOOR, dtype=torch.float64)))
        self.noise_rho = nn.Parameter(torch.full((D,), start))
        self.density_loc: Tensor | None
        self.density_inv_tril: Tensor | None
        self.density_log_norm: Tensor | None
        for buffer in ("density_loc", "density_inv_tril", "density_log_norm"):
            self.register_buffer(buffer, None)
        object.__setattr__(self, "_cat", IndependentCategorical(num_categories=K))

    def _log_prior(self, class_probs: Tensor | Sequence[float] | None) -> Tensor:
        K = self.num_categories
        if class_probs is None:
            return torch.full((K,), -math.log(K))
        probs = torch.as_tensor(class_probs, dtype=torch.float64).detach().cpu()
        if (
            tuple(probs.shape) != (K,)
            or not bool(torch.isfinite(probs).all())
            or not bool((probs > 0).all())
            or abs(float(probs.sum()) - 1) > 1e-6
        ):
            raise ValueError(
                f"{type(self).__name__} needs class_probs of shape ({K},), positive and summing "
                f"to 1 within 1e-6, got {probs.flatten()[:5].tolist()} of shape "
                f"{tuple(probs.shape)}; pass counts / counts.sum() with every class present"
            )
        return torch.log(probs).float()

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs = super()._signature_kwargs()
        kwargs.pop("event_shape", None)
        return {**kwargs, "num_categories": self.num_categories}

    def _constructor_kwargs(self) -> dict[str, object]:
        kwargs = super()._constructor_kwargs()
        for key in ("min_positive", "event_shape"):
            kwargs.pop(key, None)
        return {
            **kwargs,
            "num_categories": self.num_categories,
            "prior_scale": self._layer_prior_scale,
            "init_scale": self._layer_init_scale,
        }

    def param_specs(self) -> dict[str, ParamSpec]:
        r"""Declare ``logits``, ``bound_logits`` (``(K,)``) and ``feature_log_density`` (``()``).

        ``logits`` are :math:`\log p(\phi, y = k)` under the posterior; ``bound_logits``
        are the terms of the training bound; ``feature_log_density`` is the fitted density
        of :meth:`estimate_feature_density_` in ``eval`` mode, and NaN otherwise. None has
        a role. There is no raw layout.

        Returns
        -------
        dict of str to ParamSpec
            The three distribution parameters.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> list(kleros.layers.VariationalGenerativeClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).param_specs())
        ['logits', 'bound_logits', 'feature_log_density']
        """
        K = (self.num_categories,)
        return {
            "logits": ParamSpec(K, "logits_softmax"),
            "bound_logits": ParamSpec(K, "real"),
            "feature_log_density": ParamSpec((), "real"),
        }

    @property
    def density_estimated(self) -> bool:
        """Whether :meth:`estimate_feature_density_` has run.

        It becomes ``True`` after :meth:`estimate_feature_density_`, and when a state dict
        with a fitted density is loaded.

        See Also
        --------
        estimate_feature_density_ : Fits the density.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.VariationalGenerativeClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).density_estimated
        False
        """
        return self.density_loc is not None

    def supported_summaries(self) -> tuple[str, ...]:
        """Return ``("probs", "mode")``, and ``"feature_log_density"`` once it is estimated.

        Each is a head method of that name that takes ``p``; the exporters accept them in
        ``summaries=``.

        ``feature_log_density`` needs :meth:`estimate_feature_density_` first.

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
        >>> kleros.layers.VariationalGenerativeClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).supported_summaries()
        ('probs', 'mode')
        """
        return ("probs", "mode") + (("feature_log_density",) if self.density_estimated else ())

    def default_summaries(self) -> tuple[str, ...]:
        """Return ``("probs",)``, the class probabilities.

        These are the outputs of ``export_onnx`` and ``export_pt2`` when ``summaries=None``.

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
        >>> kleros.layers.VariationalGenerativeClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).default_summaries()
        ('probs',)
        """
        return ("probs",)

    def default_quantiles(self) -> tuple[float, ...]:
        """Return ``()``: class labels have no order, so there are no quantiles.

        The exporters name each level as SPEC §14 states and serve it next to the summaries.

        Returns
        -------
        tuple of float
            Empty.

        See Also
        --------
        default_summaries : What is served instead.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.VariationalGenerativeClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).default_quantiles()
        ()
        """
        return ()

    # ------------------------------------------------------------------ posterior

    def _unit_params(self, raw: Tensor) -> Params:
        dtype = raw.dtype
        sig2 = ((F.softplus(self.noise_rho) + _NOISE_FLOOR) ** 2).to(dtype)
        S = ((self._layer_prior_scale * (F.softplus(self.class_scale_raw) + 1e-6)) ** 2).to(dtype)
        log_prior = self.class_log_prior.to(dtype)
        r = (raw[..., None, :] - self.class_loc.to(dtype)) ** 2  # [..., K, D], centred
        c = sig2 + S
        log2pi = math.log(2 * math.pi)
        logits = log_prior - 0.5 * (r / c + torch.log(c) + log2pi).sum(-1)
        bound = log_prior - 0.5 * ((r + S) / sig2 + torch.log(sig2) + log2pi).sum(-1)
        if self.density_loc is not None and not self.training:
            density = self._density(raw)
        else:
            density = torch.full(raw.shape[:-1], math.nan, dtype=dtype, device=raw.device)
        return {"logits": logits, "bound_logits": bound, "feature_log_density": density}

    def _density(self, raw: Tensor) -> Tensor:
        assert self.density_loc is not None and self.density_inv_tril is not None
        assert self.density_log_norm is not None
        dtype = raw.dtype
        D = self.in_features
        batch = raw.shape[:-1]
        diff = raw.reshape(-1, 1, D) - self.density_loc.to(dtype)  # [B, K, D], centred
        # One matmul per class, [K, B, D] @ [K, D, D]: no [B, K, D, D] broadcast.
        z = diff.transpose(0, 1) @ self.density_inv_tril.to(dtype).transpose(-1, -2)
        log_p = self.density_log_norm.to(dtype)[:, None] - 0.5 * z.pow(2).sum(-1)  # [K, B]
        return torch.logsumexp(log_p, 0).reshape(batch)

    def _posterior_kl(self) -> Tensor:
        dtype = torch.promote_types(self.class_loc.dtype, torch.float32)
        d = (F.softplus(self.class_scale_raw) + 1e-6).to(dtype)
        r = d * d
        mean = (self.class_loc.to(dtype) / self._layer_prior_scale).pow(2).sum()
        return 0.5 * (_math.phi_ratio(r, torch.ones_like(r)).sum() + mean)

    # ------------------------------------------------------------------ density

    @torch.no_grad()
    def estimate_feature_density_(
        self, batches: Iterable[tuple[Tensor, Tensor]]
    ) -> "VariationalGenerativeClassificationCategorical":
        """Fit the class-conditional feature density by maximum likelihood, in place.

        Read more in the :ref:`User Guide <last-layer-density>`.

        Accumulates the count, mean and scatter matrix of the features of each class over
        ``batches`` in float64, merging batches with centred updates, then stores the
        means, the inverse Cholesky factors of the covariances (plus a jitter of
        ``1e-4`` times the mean feature variance) and the log normalising constants with
        the class prior. Nothing is kept between calls. Call it after training, on the
        training features, and again whenever the layers below change.

        Parameters
        ----------
        batches : iterable of (Tensor, Tensor)
            Pairs of features of shape ``(*batch_shape, in_features)`` and labels of shape
            ``batch_shape``, for example ``[(backbone(x), y)]`` or a generator over a data
            loader.

        Returns
        -------
        VariationalGenerativeClassificationCategorical
            The head itself.

        Raises
        ------
        ValueError
            If a batch has the wrong shapes or labels outside ``0, ..., K - 1``, or a class
            has no sample.

        See Also
        --------
        feature_log_density : Serves the fitted density.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.VariationalGenerativeClassificationCategorical(
        ...     in_features=2, num_categories=2
        ... )
        >>> phi = torch.tensor([[0.0, 0.0], [0.2, 0.1], [3.0, 3.0], [3.1, 2.9]])
        >>> head.estimate_feature_density_([(phi, torch.tensor([0, 0, 1, 1]))]).density_estimated
        True
        """
        K, D = self.num_categories, self.in_features
        name = type(self).__name__
        count = torch.zeros(K, dtype=torch.float64)
        mean = torch.zeros(K, D, dtype=torch.float64)
        scatter = torch.zeros(K, D, D, dtype=torch.float64)
        for features, labels in batches:
            if not isinstance(features, Tensor) or not isinstance(labels, Tensor):
                raise ValueError(
                    f"{name}.estimate_feature_density_ takes pairs of tensors (features, labels)"
                )
            if features.shape[-1:] != (D,) or labels.shape != features.shape[:-1]:
                raise ValueError(
                    f"{name}.estimate_feature_density_ expects features of shape [B..., {D}] "
                    f"and labels of shape [B...], got {tuple(features.shape)} and "
                    f"{tuple(labels.shape)}"
                )
            x = features.detach().reshape(-1, D).double().cpu()
            y = labels.detach().reshape(-1).cpu()
            if y.numel() and not bool(
                ((y >= 0) & (y < K) & (y == torch.floor(y.double()).to(y.dtype))).all()
            ):
                raise ValueError(
                    f"{name}.estimate_feature_density_ expects class indices 0, ..., {K - 1}, got "
                    f"values from {float(y.min())} to {float(y.max())}"
                )
            y = y.long()
            for k in torch.unique(y).tolist():
                xk = x[y == k]
                nb = float(len(xk))
                mb = xk.mean(0)
                cb = xk - mb
                sb = cb.T @ cb
                n = float(count[k])
                delta = mb - mean[k]
                total = n + nb
                mean[k] += delta * (nb / total)
                scatter[k] += sb + torch.outer(delta, delta) * (n * nb / total)
                count[k] = total
        missing = (count == 0).nonzero().flatten().tolist()
        if missing:
            raise ValueError(
                f"{name}.estimate_feature_density_ found no sample of classes {missing[:5]}; pass "
                "training features of every class"
            )
        cov = scatter / count[:, None, None]
        jitter = _DENSITY_JITTER * float(torch.diagonal(cov, dim1=-2, dim2=-1).mean()) + 1e-12
        cov = cov + jitter * torch.eye(D, dtype=torch.float64)
        tril = torch.linalg.cholesky(cov)
        eye = torch.eye(D, dtype=torch.float64).expand(K, D, D)
        inv = torch.linalg.solve_triangular(tril, eye, upper=False)
        log_det_half = torch.log(torch.diagonal(tril, dim1=-2, dim2=-1)).sum(-1)
        log_norm = (
            self.class_log_prior.double().cpu() - log_det_half - 0.5 * D * math.log(2 * math.pi)
        )
        device = self.class_loc.device
        self.density_loc = mean.float().to(device)
        self.density_inv_tril = inv.float().to(device)
        self.density_log_norm = log_norm.float().to(device)
        return self

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # The density buffers exist only after estimate_feature_density_: create them so
        # that a fitted state dict loads into a new head.
        for buffer in ("density_loc", "density_inv_tril", "density_log_norm"):
            key = prefix + buffer
            if key in state_dict and getattr(self, buffer) is None:
                setattr(self, buffer, torch.empty_like(state_dict[key]))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    # ------------------------------------------------------------------ summaries

    @_no_autocast
    def probs(self, p: Params) -> Tensor:
        """Compute the predictive class probabilities, ``softmax(logits)`` (exact).

        Available right after training; it does not need
        :meth:`estimate_feature_density_`.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, num_categories)
            Probabilities that sum to 1 on the last dim.

        See Also
        --------
        mode : The most probable class.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.VariationalGenerativeClassificationCategorical(
        ...     in_features=4, num_categories=2
        ... )
        >>> head.probs(head(torch.zeros(1, 4))).sum(-1).detach()
        tensor([1.])
        """
        self._check_summary("probs")
        p, _ = self._check_params(p)
        return torch.softmax(p["logits"], -1)

    @_no_autocast
    def mode(self, p: Params) -> Tensor:
        """Return the most probable class as ``int64``.

        The mean logits are divided by a temperature that grows with their epistemic
        variance, so the probabilities flatten away from the training features.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape batch_shape, dtype=int64
            Class indices.

        See Also
        --------
        probs : The class probabilities.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.VariationalGenerativeClassificationCategorical(
        ...     in_features=4, num_categories=2
        ... )
        >>> head.mode(head(torch.zeros(3, 4))).shape
        torch.Size([3])
        """
        self._check_summary("mode")
        p, _ = self._check_params(p)
        return torch.argmax(p["logits"], -1)

    @_no_autocast
    def feature_log_density(self, p: Params) -> Tensor:
        r"""Return the fitted log density of the features, an out-of-distribution score.

        :math:`\log \sum_k \pi_k N(\phi \mid \hat\mu_k, \hat\Sigma_k)` with the
        maximum-likelihood fit of :meth:`estimate_feature_density_`. Lower means further
        from the training data. On MNIST against FashionMNIST its AUROC is 0.97–0.98
        (design 0002, E5). Computed in ``eval`` mode; NaN in training mode.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head in ``eval`` mode.

        Returns
        -------
        Tensor of shape batch_shape
            Log densities, in nats.

        Raises
        ------
        ValueError
            If :meth:`estimate_feature_density_` has not run; the message says so.

        See Also
        --------
        estimate_feature_density_ : Fits the density.
        probs : Its maximum is a score that needs no fit.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.VariationalGenerativeClassificationCategorical(
        ...     in_features=2, num_categories=2
        ... ).eval()
        >>> phi = torch.tensor([[0.0, 0.0], [0.2, 0.1], [3.0, 3.0], [3.1, 2.9]])
        >>> _ = head.estimate_feature_density_([(phi, torch.tensor([0, 0, 1, 1]))])
        >>> head.feature_log_density(head(phi)).shape
        torch.Size([4])
        """
        self._check_summary("feature_log_density")
        p, _ = self._check_params(p)
        return p["feature_log_density"]

    # ------------------------------------------------------------------ hooks

    def _in_support(self, y: Tensor) -> Tensor:
        return self._cat._in_support(y)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        return self._cat._log_prob({"logits": p["logits"]}, y)

    def _train_nll(self, p: Params, y: Tensor) -> Tensor:
        valid = self._cat._in_support(y)
        index = torch.where(valid, y, torch.zeros_like(y)).long()[..., None]
        bound = torch.gather(p["bound_logits"], -1, index)[..., 0]
        nll = torch.logsumexp(p["logits"], -1) - bound
        return torch.where(valid, nll, torch.full_like(nll, torch.inf))

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        raise _no_order(type(self).__name__, "cdf")

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        raise _no_order(type(self).__name__, "quantiles")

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
        return self._cat._transform_noise({"logits": p["logits"]}, noise)

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Categorical(logits=p["logits"])

    def _summary_hint(self, name: str) -> str:
        if name == "feature_log_density" and not self.density_estimated:
            return (
                "; call head.estimate_feature_density_([(features, labels)]) on the training "
                "features first"
            )
        return ""
