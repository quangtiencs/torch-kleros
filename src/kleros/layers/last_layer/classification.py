"""Variational Bayesian last layers for classification (design 0002)."""

import math
from collections.abc import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import ParamSpec, _no_autocast
from kleros.layers.heads.categorical import IndependentCategorical
from kleros.layers.last_layer._base import (
    _FeatureDensity,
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
from kleros.layers.last_layer._fit import (
    check_fit_args,
    check_mm_args,
    fit_discriminative,
    fit_sparse_gp_classification,
    warn_not_converged,
)
from kleros.layers.last_layer._gp import _SparseGP, check_kernel, check_num_inducing

__all__ = [
    "SparseGPClassificationCategorical",
    "VariationalDiscriminativeClassificationCategorical",
    "VariationalGenerativeClassificationCategorical",
]

# Floor of the feature noise of the generative head, in feature units.
_NOISE_FLOOR = 1e-6
# The reason the tail risk raises, the categorical head's (SPEC §9.17).
_NOMINAL_TAIL_ERROR = IndependentCategorical._tail_error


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
        ``1/sqrt(in_features)``, which assumes features of order 1 each. Behind
        :class:`RandomFourierFeatures`, whose outputs have norm 1, pass 1.0.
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

    :meth:`~kleros.layers.DistributionHead.entropy` is that of the predictive class
    probabilities that ``log_prob`` gives, :math:`-\sum_k p_k \log p_k`.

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

    has_entropy = True
    _tail_error = _NOMINAL_TAIL_ERROR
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
        """Return ``("probs", "mode", "epistemic_stddev", "entropy")``.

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
        ('probs', 'mode', 'epistemic_stddev', 'entropy')
        """
        return ("probs", "mode", "epistemic_stddev") + self._entropy_summary()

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

    def fit_posterior_(
        self,
        batches: Iterable[tuple[Tensor, ...]],
        *,
        num_train: int | None = None,
        kl_weight: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-9,
    ) -> "VariationalDiscriminativeClassificationCategorical":
        r"""Set the posterior to the optimum of the bound for fixed features, in place.

        Read more in the :ref:`User Guide <last-layer-fit>`.

        For fixed features, the bound that :class:`~kleros.losses.ELBOLoss` minimises,
        the Jensen bound plus the KL divergence, separates: its covariance has a closed
        form, and its means minimise a convex function, solved by majorize-minimize steps
        (generalized EM). This method reads ``batches`` once, solves both, and writes
        ``weight_loc``, ``bias_loc`` and ``scale_tril_raw``. It adds no parameter, changes
        nothing else and keeps nothing between calls; the means start from the current
        ones.

        Call it after training, with the layers below in ``eval`` mode, on the training
        features; skipping it is safe. When the features are fixed (a
        :class:`RandomFourierFeatures` layer, a frozen backbone), call it in place of
        training the head. Call it again whenever the layers below change.

        Parameters
        ----------
        batches : iterable of tuple of Tensor
            Pairs ``(features, y)`` or triples ``(features, y, mask)``: features of shape
            ``(*batch_shape, in_features)``, class indices of shape
            ``(*batch_shape, *event_shape)``, and a bool mask of shape ``batch_shape`` or
            ``(*batch_shape, *event_shape)``, ``True`` = observed, as the loss takes them.
            For example ``[(backbone(x), y)]`` or a generator over a data loader: it is
            read once.
        num_train : int, default=None
            ``num_train`` of the :class:`~kleros.losses.ELBOLoss` whose bound is
            minimised. ``None`` means the number of rows of ``batches``; pass the training
            set size when ``batches`` holds a sample of it.
        kl_weight : float, default=1.0
            ``kl_weight`` of that loss, ``> 0``.
        max_iter : int, default=1000
            Largest number of accelerated majorize-minimize steps.
        tol : float, default=1e-9
            The steps stop when the bound changes by less than ``tol``, relative.

        Returns
        -------
        VariationalDiscriminativeClassificationCategorical
            The head itself.

        Raises
        ------
        ValueError
            If a batch is not a pair or a triple of tensors of matching shapes, an observed
            label is not a class index, ``batches`` has no row, ``num_train``,
            ``kl_weight``, ``max_iter`` or ``tol`` is invalid, or the posterior is narrower
            than the head can store (a conditional standard deviation, a diagonal entry of
            the Cholesky factor of the covariance, below ``2e-6`` times the prior's).
        TypeError
            If ``mask`` is not a bool tensor.

        Warns
        -----
        UserWarning
            If the steps reach ``max_iter`` before converging. The posterior is then the
            last step, never worse than the start.

        See Also
        --------
        kleros.losses.ELBOLoss : The bound this method minimises.
        SparseGPClassificationCategorical.fit_posterior_ : The same for the sparse GP
            classifier.

        Notes
        -----
        With the whitened features :math:`u = s \odot \tilde\phi` and
        :math:`G = \sum u u^\top` over the observed labels, scaled by ``num_train`` over
        the number of rows, the covariance shared by the :math:`E K` weight rows is

        .. math::

            C^{-1} = I + \frac{G}{\beta E K},

        with :math:`\beta` = ``kl_weight``; a diagonal covariance takes
        :math:`1 / \operatorname{diag} C^{-1}`. It depends on neither the labels nor the
        means, because the Jensen bound adds the same variance to every logit.
        The means minimise a convex function, an L2-penalised multinomial logistic loss,
        by majorize-minimize steps [1]_ [2]_: Böhning's bound
        :math:`\tfrac12 (I - \mathbf{1}\mathbf{1}^\top / K)` on the Hessian of the
        cross-entropy in the logits [3]_ gives a quadratic majorizer with a fixed matrix,
        factored once, whose minimiser is the next step; so the bound never rises, and the
        steps reach the optimum from any start. SQUAREM extrapolation [4]_ cuts their
        number about tenfold (15 to 40 steps in design 0020); an extrapolation is kept
        only when it lowers the bound. The features of ``batches`` are kept for the
        duration of the call at their own precision (float32 for float32 features), about
        :math:`N n` floats for :math:`N` rows; each step is one pass over them in float64
        chunks, :math:`O(N n K)`.

        References
        ----------
        .. [1] A. P. Dempster, N. M. Laird and D. B. Rubin, "Maximum likelihood from
           incomplete data via the EM algorithm", J. R. Stat. Soc. B 39, 1977.
           :doi:`10.1111/j.2517-6161.1977.tb01600.x`
        .. [2] D. R. Hunter and K. Lange, "A tutorial on MM algorithms", The American
           Statistician 58, 2004. :doi:`10.1198/0003130042836`
        .. [3] D. Böhning, "Multinomial logistic regression algorithm", Annals of the
           Institute of Statistical Mathematics 44, 1992. :doi:`10.1007/BF00048682`
        .. [4] R. Varadhan and C. Roland, "Simple and globally convergent methods for
           accelerating the convergence of any EM algorithm", Scandinavian Journal of
           Statistics 35, 2008. :doi:`10.1111/j.1467-9469.2007.00585.x`

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> _ = torch.manual_seed(0)
        >>> phi = torch.randn(600, 2)
        >>> y = (phi @ torch.tensor([[2.0, -1.0, -1.0], [0.0, 1.7, -1.7]])).argmax(-1)
        >>> head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
        ...     in_features=2, num_categories=3
        ... )
        >>> head = head.fit_posterior_([(phi, y)])
        >>> accuracy = (head.mode(head(phi)) == y).float().mean()
        >>> bool(accuracy > 0.9)
        True
        """
        name = type(self).__name__
        check_fit_args(name, num_train, kl_weight)
        check_mm_args(name, max_iter, tol)
        if not fit_discriminative(self, batches, num_train, float(kl_weight), max_iter, tol):
            warn_not_converged(name, max_iter, tol)
        return self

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

    def _entropy(self, p: Params) -> Tensor:
        # Of the predictive class probabilities, as log_prob gives them.
        return self._cat._entropy({"logits": self._mean_field_logits(p)})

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


class VariationalGenerativeClassificationCategorical(_FeatureDensity, _LastLayerHead):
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

    :meth:`~kleros.layers.DistributionHead.entropy` is that of the predictive class
    probabilities that ``log_prob`` gives, :math:`-\sum_k p_k \log p_k`.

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

    has_entropy = True
    _tail_error = _NOMINAL_TAIL_ERROR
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
        self._init_density()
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
        return self._density_estimated()

    def supported_summaries(self) -> tuple[str, ...]:
        """Return ``("probs", "mode", "entropy")``, and ``"feature_log_density"`` once estimated.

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
        ('probs', 'mode', 'entropy')
        """
        density = ("feature_log_density",) if self.density_estimated else ()
        return ("probs", "mode") + self._entropy_summary() + density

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
        self._fit_density(batches, self.class_log_prior)
        return self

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

    def _entropy(self, p: Params) -> Tensor:
        # Of the predictive class probabilities, as log_prob gives them.
        return self._cat._entropy({"logits": p["logits"]})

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
        return self._density_hint(name)


EXPECTED_NLL = ("jensen", "delta")


class SparseGPClassificationCategorical(_SparseGP, _FeatureDensity, _LastLayerHead):
    r"""Sparse variational Gaussian-process last layer for classification, Categorical.

    Replaces the last linear layer of the network by one Gaussian process per class with
    an RBF or a Matérn kernel on the features, approximated with ``num_inducing``
    inducing points.
    Its class probabilities flatten away from the training features in every direction,
    and it serves the predictive ``entropy``, an ``ood_score`` and, once fitted, a
    ``feature_log_density`` from the same deterministic forward pass. Pair it with a
    backbone of spectral layers, which keeps distances between inputs in the features.

    Read more in the :ref:`User Guide <sparse-gp>`.

    Parameters
    ----------
    in_features : int
        Number of features of the layer below. ``input_size`` equals it.
    num_categories : int
        Number of classes :math:`K \ge 2`.
    num_inducing : int, default=50
        Number of inducing points :math:`M`, shared by the classes. The cost per sample is
        :math:`O(M D + M^2 + M K)`. Use at least ``2 * num_categories``.
    kernel : {"rbf", "matern32", "matern52"}, default="rbf"
        Correlation of the logits between two features, as a function of their
        distance; those of :class:`SparseGPRegressionNormal`. ``"rbf"`` makes the
        logits infinitely differentiable, ``"matern52"`` and ``"matern32"`` twice and
        once.
    expected_nll : {"jensen", "delta"}, default="jensen"
        Deterministic training objective. ``"jensen"`` is a bound that penalises the
        latent variance equally everywhere, so the variance and the features measure the
        coverage of the training data: the better choice for out-of-distribution
        detection. ``"delta"`` is a second-order approximation that leaves the variance
        free where the prediction is confident, as Monte Carlo training does: better
        calibrated ``entropy``. It changes training only.

    Attributes
    ----------
    num_categories : int
        Number of classes.
    in_features : int
        Number of features the head expects.
    num_inducing : int
        Number of inducing points.
    inducing_points : torch.nn.Parameter of shape (num_inducing, in_features)
        The inducing points :math:`Z`, in feature space. Set them with
        :meth:`init_inducing_` before training.
    inducing_initialised : Tensor, dtype=bool
        Buffer: whether :meth:`init_inducing_` has run.
    density_estimated : bool
        Whether :meth:`estimate_feature_density_` has run, so that
        :meth:`feature_log_density` can be served.
    ood_reference : Tensor of shape (1001,) or None
        Buffer: quantiles of ``-feature_log_density`` on validation data, set by
        :meth:`estimate_ood_reference_`; ``None`` before.
    sampling : bool
        Always ``False``: the head never samples its weights.

    Raises
    ------
    ValueError
        If ``in_features``, ``num_categories`` or ``num_inducing`` is invalid,
        ``kernel`` is not one of the three names, or ``expected_nll`` is not
        ``"jensen"`` or ``"delta"``.

    Warns
    -----
    UserWarning
        On the first loss and at export, if :meth:`init_inducing_` has not run. At
        export, if the lengthscale exceeds the largest distance between inducing points,
        or if ``num_inducing < 2 * num_categories``.

    See Also
    --------
    VariationalDiscriminativeClassificationCategorical : A Bayesian linear last layer:
        cheaper, but its epistemic score misses inputs between classes.
    VariationalGenerativeClassificationCategorical : Exact probabilities and the same
        fitted feature density, without a distance-aware latent variance.
    SpectralLinear : The backbone layer that keeps the features distance-aware.

    Notes
    -----
    Logit :math:`k` is :math:`f_k(\phi)`, with independent Gaussian processes
    :math:`f_k \sim GP(c_k, k)` and the kernel
    :math:`k(\phi, \phi') = \sigma_0^2 \rho(\lVert \phi - \phi' \rVert / \ell)` of
    :class:`SparseGPRegressionNormal`, :math:`\rho` the RBF or a Matérn correlation.
    The posterior of the values at the inducing points is whitened [1]_ as for
    :class:`SparseGPRegressionNormal`, with :math:`q(v_k) = N(m_k, S)` and one
    :math:`S` shared by the classes, so every logit has the mean
    :math:`\mu_k = c_k + a^\top m_k` and the same variance
    :math:`\sigma_f^2 = \sigma_0^2 - \lVert a \rVert^2 + \lVert L_S^\top a \rVert^2`,
    :math:`a = L^{-1} k(Z, \phi)`. The distribution parameters are ``logits``
    :math:`= \mu`, ``epistemic_scale`` :math:`= \sigma_f`, ``ood_score``
    :math:`= \min(1, \sigma_f^2 / \sigma_0^2)`, ``feature_log_density`` (NaN until
    :meth:`estimate_feature_density_` has run, and in training mode) and ``ood_rank``, the
    mid-rank of ``-feature_log_density`` among its quantiles on validation data (NaN until
    :meth:`estimate_ood_reference_` has run, and in training mode).

    ``train_nll`` is, with ``expected_nll="jensen"``, the bound

    .. math::

        -E_q \log \mathrm{softmax}(f)_y \le -\mu_y + \operatorname{logsumexp}(\mu)
        + \tfrac12 \sigma_f^2,

    and with ``"delta"`` the second-order approximation
    :math:`-\mu_y + \operatorname{logsumexp}(\mu) + \tfrac12 \sigma_f^2 \sum_k p_k(1 - p_k)`,
    :math:`p = \mathrm{softmax}(\mu)`, which is not a bound. Add the centred KL divergence
    of :meth:`kl`: use :class:`~kleros.losses.ELBOLoss`. ``log_prob``, :meth:`probs` and
    :meth:`entropy` use the mean-field approximation [2]_

    .. math::

        p(y = k \mid x) \approx \mathrm{softmax}\left(\mu /
        \sqrt{1 + \lambda_K \sigma_f^2}\right)_k, \qquad
        \lambda_K = \frac{\pi}{8}\frac{K}{K - 1},

    accurate because the classes share :math:`\sigma_f^2`. Samples draw the logits and
    then a label, ``eps`` and ``u`` noise, so averaging served draws gives the exact
    predictive. :meth:`mode` is ``argmax`` of :math:`\mu`. There is no cdf and no
    quantile (labels have no order) and no ``rsample``.

    Two out-of-distribution scores are served. ``ood_score`` is the share of the prior
    variance left, in ``[0, 1]``. :meth:`feature_log_density` is the density of
    :meth:`estimate_feature_density_`: class means and full covariances fitted to the
    training features after training, as deep deterministic uncertainty [3]_, the best
    score measured in design 0006 (AUROC 0.99 on MNIST against FashionMNIST, against
    0.94 for ``ood_score``), and :meth:`ood_rank` ranks it against validation data, so
    that its thresholds mean the same for every model. Read it together with
    :meth:`entropy`: a familiar input with a high entropy is ambiguous, an unfamiliar one
    is out of distribution.
    Numerics and export are those of :class:`SparseGPRegressionNormal`. This is the
    classification of DUE [4]_ with one kernel and one :math:`S` shared by the classes
    and deterministic training (design 0006).

    References
    ----------
    .. [1] J. Hensman, A. Matthews and Z. Ghahramani, "Scalable variational Gaussian
       process classification", AISTATS 2015. :arxiv:`1411.2005`
    .. [2] Lu, Z., Ie, E. and Sha, F. (2020). Mean-field approximation to Gaussian-softmax
       integral with application to uncertainty estimation. :arxiv:`2006.07584`.
    .. [3] Mukhoti, J., Kirsch, A., van Amersfoort, J., Torr, P. H. S. and Gal, Y. (2023).
       Deep deterministic uncertainty: a new simple baseline. :arxiv:`2102.11582`.
    .. [4] J. van Amersfoort, L. Smith, A. Jesson, O. Key and Y. Gal, "On feature
       collapse and deep kernel learning for single forward pass uncertainty", 2021.
       :arxiv:`2102.11409`

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> torch.manual_seed(0)  # doctest: +ELLIPSIS
    <torch._C.Generator object at ...>
    >>> x, y = torch.randn(200, 2), torch.arange(200) % 3
    >>> backbone = kleros.layers.SpectralLinear(in_features=2, out_features=16, coeff=0.95)
    >>> head = kleros.layers.SparseGPClassificationCategorical(
    ...     in_features=16, num_categories=3, num_inducing=10
    ... )
    >>> with torch.no_grad():
    ...     head = head.init_inducing_(backbone(x))
    >>> model = nn.Sequential(backbone, head)
    >>> loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y))
    >>> params = model(x[:8])
    >>> loss_fn(params, y[:8]).shape
    torch.Size([])
    >>> head.probs(params).shape, head.entropy(params).shape
    (torch.Size([8, 3]), torch.Size([8]))
    >>> with torch.no_grad():
    ...     head = head.estimate_feature_density_([(backbone(x), y)])
    >>> head.feature_log_density(model.eval()(x[:8])).shape
    torch.Size([8])
    """

    has_entropy = True
    _tail_error = _NOMINAL_TAIL_ERROR
    _noise_names = ("eps", "u")
    _cat: IndependentCategorical  # labels, support and sampling; not a submodule

    def __init__(
        self,
        *,
        in_features: int,
        num_categories: int,
        num_inducing: int = 50,
        kernel: str = "rbf",
        expected_nll: str = "jensen",
    ) -> None:
        name = type(self).__name__
        self.num_categories = _check_num_categories(name, num_categories)
        num_inducing = check_num_inducing(name, num_inducing)
        kernel = check_kernel(name, kernel)
        if expected_nll not in EXPECTED_NLL:
            raise ValueError(
                f'{name} takes expected_nll="jensen" (a bound, best for out-of-distribution '
                f'detection) or "delta" (best calibrated entropy), got {expected_nll!r}'
            )
        super().__init__(in_features=in_features)
        K = self.num_categories
        self._expected_nll = expected_nll
        self._lambda = math.pi / 8 * K / (K - 1)
        self._init_gp(K, num_inducing, kernel)
        self._init_density()
        object.__setattr__(self, "_cat", IndependentCategorical(num_categories=K))

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs = super()._signature_kwargs()
        kwargs.pop("event_shape", None)
        kwargs["num_categories"] = self.num_categories
        if self.num_inducing != 50:
            kwargs["num_inducing"] = self.num_inducing
        if self.kernel != "rbf":
            kwargs["kernel"] = self.kernel
        if self._expected_nll != "jensen":
            kwargs["expected_nll"] = self._expected_nll
        return kwargs

    def _constructor_kwargs(self) -> dict[str, object]:
        kwargs = super()._constructor_kwargs()
        for key in ("min_positive", "event_shape", "target_loc", "target_scale"):
            kwargs.pop(key, None)
        return {
            **kwargs,
            "num_categories": self.num_categories,
            "num_inducing": self.num_inducing,
            "kernel": self.kernel,
            "expected_nll": self._expected_nll,
        }

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``logits`` (``(K,)``), ``epistemic_scale`` and the three scores.

        ``logits`` are the posterior means of the logits; ``epistemic_scale`` is the
        standard deviation that every logit shares; ``ood_score`` is the share of the prior
        variance left; ``feature_log_density`` is the fitted density of
        :meth:`estimate_feature_density_` and ``ood_rank`` its rank among validation
        inputs, both in ``eval`` mode once estimated, and NaN otherwise. The last four have
        shape ``()``. None has a role. There is no raw layout.

        Returns
        -------
        dict of str to ParamSpec
            The five distribution parameters.

        See Also
        --------
        DistributionHead.param_specs : The contract of this method.

        Examples
        --------
        >>> import kleros
        >>> list(kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).param_specs())
        ['logits', 'epistemic_scale', 'ood_score', 'feature_log_density', 'ood_rank']
        """
        return {
            "logits": ParamSpec((self.num_categories,), "logits_softmax"),
            "epistemic_scale": ParamSpec((), "positive"),
            "ood_score": ParamSpec((), "real"),
            "feature_log_density": ParamSpec((), "real"),
            "ood_rank": ParamSpec((), "real"),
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
        >>> kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).density_estimated
        False
        """
        return self._density_estimated()

    def supported_summaries(self) -> tuple[str, ...]:
        """Return ``("probs", "mode", "entropy", "ood_score")``, and the fitted scores.

        Each is a head method of that name that takes ``p``; the exporters accept them in
        ``summaries=``. ``"feature_log_density"`` joins them once
        :meth:`estimate_feature_density_` has run, and ``"ood_rank"`` once
        :meth:`estimate_ood_reference_` has.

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
        >>> kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).supported_summaries()
        ('probs', 'mode', 'entropy', 'ood_score')
        """
        density = ("feature_log_density",) if self.density_estimated else ()
        rank = ("ood_rank",) if self.ood_reference is not None else ()
        return ("probs", "mode", "entropy", "ood_score") + density + rank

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
        >>> kleros.layers.SparseGPClassificationCategorical(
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
        >>> kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=4, num_categories=3
        ... ).default_quantiles()
        ()
        """
        return ()

    # ------------------------------------------------------------------ fitting

    def init_inducing_(
        self, features: Tensor, generator: torch.Generator | None = None
    ) -> "SparseGPClassificationCategorical":
        """Set the inducing points to training features, and the lengthscale to their spread.

        Draws ``num_inducing`` rows of ``features`` without replacement as the inducing
        points, and sets the lengthscale to the mean distance between at most 1000 rows.
        The variational posterior restarts at the prior. Call it once before training,
        under :func:`torch.no_grad`, with the features of a few thousand training inputs
        of every class.

        Parameters
        ----------
        features : Tensor of shape (N, in_features)
            Features of training inputs, ``backbone(x_train)``. ``N >= num_inducing``.
        generator : torch.Generator, default=None
            Random generator of the draw. ``None`` means the global one.

        Returns
        -------
        SparseGPClassificationCategorical
            The head itself.

        Raises
        ------
        ValueError
            If ``features`` does not have ``in_features`` columns, has fewer rows than
            ``num_inducing`` or than 2, is not finite, or has all rows equal.

        See Also
        --------
        estimate_feature_density_ : The step after training.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=4, num_categories=3, num_inducing=10
        ... )
        >>> bool(head.init_inducing_(torch.randn(100, 4)).inducing_initialised)
        True
        """
        self._init_inducing(features, generator)
        return self

    def estimate_feature_density_(
        self, batches: Iterable[tuple[Tensor, Tensor]]
    ) -> "SparseGPClassificationCategorical":
        """Fit the class-conditional feature density by maximum likelihood, in place.

        Accumulates the count, mean and scatter matrix of the features of each class over
        ``batches`` in float64, merging batches with centred updates, then stores the
        means, the inverse Cholesky factors of the covariances (plus a jitter of
        ``1e-4`` times the mean feature variance) and the log normalising constants with
        the class shares of ``batches`` as prior. Nothing else is kept between calls; the
        reference of :meth:`estimate_ood_reference_`, which ranked the old density, is
        dropped. Call it after training, under :func:`torch.no_grad`, on the training
        features, and again whenever the layers below change. The estimator is that of
        :meth:`VariationalGenerativeClassificationCategorical.estimate_feature_density_`.

        Parameters
        ----------
        batches : iterable of (Tensor, Tensor)
            Pairs of features of shape ``(*batch_shape, in_features)`` and labels of shape
            ``batch_shape``, for example ``[(backbone(x), y)]`` or a generator over a data
            loader.

        Returns
        -------
        SparseGPClassificationCategorical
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
        >>> head = kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=2, num_categories=2
        ... )
        >>> phi = torch.tensor([[0.0, 0.0], [0.2, 0.1], [3.0, 3.0], [3.1, 2.9]])
        >>> head.estimate_feature_density_([(phi, torch.tensor([0, 0, 1, 1]))]).density_estimated
        True
        """
        self._fit_density(batches, None)
        self.ood_reference = None  # it ranked the old density
        return self

    def estimate_ood_reference_(
        self, batches: Tensor | Iterable[Tensor]
    ) -> "SparseGPClassificationCategorical":
        """Store the quantiles of ``-feature_log_density`` on validation features.

        Read more in the :ref:`User Guide <sparse-gp-rank>`.

        Computes the negative fitted log density of every row of ``batches`` and stores
        1001 quantiles of it, at the levels ``0, 0.001, ..., 1``, as the buffer
        ``ood_reference``, for :meth:`ood_rank`. Nothing else is kept between calls. Call
        it after :meth:`estimate_feature_density_`, under :func:`torch.no_grad`, on
        held-out validation features: the density is fitted to the training features,
        which would look more familiar than any new input. Call both again whenever the
        model changes.

        Parameters
        ----------
        batches : Tensor or iterable of Tensor
            Features of shape ``(*batch_shape, in_features)``, for example
            ``backbone(x_val)`` or a generator over a data loader. Labels are not needed.

        Returns
        -------
        SparseGPClassificationCategorical
            The head itself.

        Raises
        ------
        ValueError
            If :meth:`estimate_feature_density_` has not run, a batch does not have
            ``in_features`` columns, there are no rows, or a score is not finite.

        See Also
        --------
        ood_rank : Serves the rank against this reference.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=2, num_categories=2
        ... )
        >>> x, y = torch.randn(200, 2), torch.arange(200) % 2
        >>> head = head.estimate_feature_density_([(x, y)])
        >>> head.estimate_ood_reference_(torch.randn(100, 2)).ood_reference.shape
        torch.Size([1001])
        """
        if not self.density_estimated:
            raise ValueError(
                f"{type(self).__name__}.estimate_ood_reference_ ranks feature_log_density, "
                "which is not fitted yet; call head.estimate_feature_density_([(features, "
                "labels)]) on the training features first"
            )
        self._fit_ood_reference(batches)
        return self

    # ------------------------------------------------------------------ posterior

    def _unit_params(self, raw: Tensor) -> Params:
        mean, var, s0 = self._gp(raw)
        nan = torch.full(raw.shape[:-1], math.nan, dtype=raw.dtype, device=raw.device)
        density = rank = nan
        if self.density_loc is not None and not self.training:
            density = self._density(raw)
            if self.ood_reference is not None:
                rank = self._ood_rank(-density)
        return {
            "logits": mean,
            "epistemic_scale": torch.sqrt(var + torch.finfo(raw.dtype).tiny),
            "ood_score": torch.clamp(var / s0, 0, 1),
            "feature_log_density": density,
            "ood_rank": rank,
        }

    def fit_posterior_(
        self,
        batches: Iterable[tuple[Tensor, ...]],
        *,
        num_train: int | None = None,
        kl_weight: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-9,
    ) -> "SparseGPClassificationCategorical":
        r"""Set ``q(u)`` to the optimum of the bound for fixed features, in place.

        Read more in the :ref:`User Guide <sparse-gp-fit>`.

        For fixed features and hyper-parameters, the bound that
        :class:`~kleros.losses.ELBOLoss` minimises with ``expected_nll="jensen"``
        separates: the covariance of the whitened ``q(u)`` has a closed form, and its
        means and ``constant`` minimise a convex function, solved by majorize-minimize
        steps (generalized EM). This method reads ``batches`` once, solves both, and
        writes ``inducing_loc``, ``constant`` and ``scale_tril_raw``. The inducing points,
        the kernel hyper-parameters, the feature density and everything else are
        unchanged; the means start from the current ones.

        Call it after training, with the layers below in ``eval`` mode, on the training
        features; skipping it is safe. When the features and hyper-parameters are fixed,
        call it in place of training ``q(u)``. Call it again whenever they change.

        Parameters
        ----------
        batches : iterable of tuple of Tensor
            Pairs ``(features, y)`` or triples ``(features, y, mask)``: features of shape
            ``(*batch_shape, in_features)``, class indices of shape
            ``(*batch_shape, *event_shape)``, and a bool mask of shape ``batch_shape`` or
            ``(*batch_shape, *event_shape)``, ``True`` = observed, as the loss takes them.
            For example ``[(backbone(x), y)]`` or a generator over a data loader: it is
            read once.
        num_train : int, default=None
            ``num_train`` of the :class:`~kleros.losses.ELBOLoss` whose bound is
            minimised. ``None`` means the number of rows of ``batches``; pass the training
            set size when ``batches`` holds a sample of it.
        kl_weight : float, default=1.0
            ``kl_weight`` of that loss, ``> 0``.
        max_iter : int, default=1000
            Largest number of accelerated majorize-minimize steps.
        tol : float, default=1e-9
            The steps stop when the bound changes by less than ``tol``, relative.

        Returns
        -------
        SparseGPClassificationCategorical
            The head itself.

        Raises
        ------
        ValueError
            If ``expected_nll="delta"``, a batch is not a pair or a triple of tensors of
            matching shapes, an observed label is not a class index, ``batches`` has no row,
            ``num_train``, ``kl_weight``, ``max_iter`` or ``tol`` is invalid, or the
            posterior is narrower than the head can store (a conditional standard deviation,
            a diagonal entry of the Cholesky factor of the covariance, below ``2e-6`` times
            the prior's).
        TypeError
            If ``mask`` is not a bool tensor.

        Warns
        -----
        UserWarning
            If the steps reach ``max_iter`` before converging. The posterior is then the
            last step, never worse than the start.

        See Also
        --------
        kleros.losses.ELBOLoss : The bound this method minimises.
        VariationalDiscriminativeClassificationCategorical.fit_posterior_ : The same for
            linear logits.
        SparseGPRegressionNormal.fit_posterior_ : The closed form of the regression head.

        Notes
        -----
        With the rows :math:`a = L^{-1} k(Z, \phi)` and :math:`G_a = \sum a a^\top` over
        the observed labels, scaled by ``num_train`` over the number of rows, the
        covariance of the whitened ``q(u)``, one for the :math:`K` latent functions, is

        .. math::

            S^{-1} = I + \frac{G_a}{\beta K},

        with :math:`\beta` = ``kl_weight``. The ``constant`` has no prior. Only the
        ``"jensen"`` objective is a bound whose variance term does not depend on the
        means; ``"delta"`` couples them through the probabilities and raises.
        The means minimise a convex function, an L2-penalised multinomial logistic loss,
        by majorize-minimize steps [1]_ [2]_: Böhning's bound
        :math:`\tfrac12 (I - \mathbf{1}\mathbf{1}^\top / K)` on the Hessian of the
        cross-entropy in the logits [3]_ gives a quadratic majorizer with a fixed matrix,
        factored once, whose minimiser is the next step; so the bound never rises, and the
        steps reach the optimum from any start. SQUAREM extrapolation [4]_ cuts their
        number about tenfold (15 to 40 steps in design 0020); an extrapolation is kept
        only when it lowers the bound. The features of ``batches`` are kept for the
        duration of the call at their own precision (float32 for float32 features), about
        :math:`N n` floats for :math:`N` rows; each step is one pass over them in float64
        chunks, :math:`O(N n K)`.

        References
        ----------
        .. [1] A. P. Dempster, N. M. Laird and D. B. Rubin, "Maximum likelihood from
           incomplete data via the EM algorithm", J. R. Stat. Soc. B 39, 1977.
           :doi:`10.1111/j.2517-6161.1977.tb01600.x`
        .. [2] D. R. Hunter and K. Lange, "A tutorial on MM algorithms", The American
           Statistician 58, 2004. :doi:`10.1198/0003130042836`
        .. [3] D. Böhning, "Multinomial logistic regression algorithm", Annals of the
           Institute of Statistical Mathematics 44, 1992. :doi:`10.1007/BF00048682`
        .. [4] R. Varadhan and C. Roland, "Simple and globally convergent methods for
           accelerating the convergence of any EM algorithm", Scandinavian Journal of
           Statistics 35, 2008. :doi:`10.1111/j.1467-9469.2007.00585.x`

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(400, 2)
        >>> y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
        >>> head = kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=2, num_categories=3, num_inducing=20
        ... )
        >>> head = head.init_inducing_(x)
        >>> head = head.fit_posterior_([(x, y)])
        >>> accuracy = (head.mode(head(x)) == y).float().mean()
        >>> bool(accuracy > 0.9)
        True
        """
        name = type(self).__name__
        if self._expected_nll != "jensen":
            raise ValueError(
                f'{name}.fit_posterior_ needs expected_nll="jensen", got '
                f'{self._expected_nll!r}: "delta" is not a bound, and its variance term '
                'depends on the means; train with Adam, or build the head with "jensen"'
            )
        check_fit_args(name, num_train, kl_weight)
        check_mm_args(name, max_iter, tol)
        if not fit_sparse_gp_classification(
            self, batches, num_train, float(kl_weight), max_iter, tol
        ):
            warn_not_converged(name, max_iter, tol)
        return self

    def _ood_raw(self, raw: Tensor) -> Tensor:
        return -self._density(raw)

    def _posterior_kl(self) -> Tensor:
        return self._gp_kl()

    def _mean_field_logits(self, p: Params) -> Tensor:
        v = p["epistemic_scale"] ** 2
        return p["logits"] / torch.sqrt(1 + self._lambda * v)[..., None]

    # ------------------------------------------------------------------ summaries

    @_no_autocast
    def probs(self, p: Params) -> Tensor:
        """Compute the predictive class probabilities, mean-field approximation.

        The mean logits are divided by a temperature that grows with their shared
        variance, so the probabilities flatten away from the training features.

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
        entropy : The uncertainty of these probabilities.
        mode : The most probable class.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=4, num_categories=2
        ... )
        >>> head.probs(head(torch.zeros(1, 4))).detach()  # before training: uniform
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
        Tensor of shape batch_shape, dtype=int64
            Class indices.

        See Also
        --------
        probs : The class probabilities.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=4, num_categories=2
        ... )
        >>> head.mode(head(torch.zeros(3, 4))).shape
        torch.Size([3])
        """
        self._check_summary("mode")
        p, _ = self._check_params(p)
        return torch.argmax(p["logits"], -1)

    @_no_autocast
    def entropy(self, p: Params) -> Tensor:
        r"""Return the entropy of the predictive class probabilities, in nats.

        :math:`-\sum_k p_k \log p_k` with the mean-field :meth:`probs`: 0 for a certain
        prediction, :math:`\log K` for a uniform one. It is high for ambiguous inputs
        (aleatoric) and for unfamiliar ones (epistemic); read it with
        :meth:`feature_log_density` or :meth:`ood_score` to tell them apart.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape batch_shape
            Entropies, in ``[0, log K]``.

        See Also
        --------
        probs : The probabilities whose entropy this is.
        feature_log_density : The out-of-distribution score to read with it.

        Examples
        --------
        >>> import math
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=4, num_categories=2
        ... )
        >>> h = head.entropy(head(torch.zeros(1, 4))).detach()  # uniform: log 2
        >>> round(float(h) / math.log(2), 4)
        1.0
        """
        self._check_summary("entropy")
        p, _ = self._check_params(p)
        z = self._mean_field_logits(p)
        return -(torch.softmax(z, -1) * torch.log_softmax(z, -1)).sum(-1)

    @_no_autocast
    def ood_score(self, p: Params) -> Tensor:
        r"""Return the out-of-distribution score :math:`\min(1, \sigma_f^2 / \sigma_0^2)`.

        The share of the prior variance of the logits that the training data has not
        explained: 0 on well-covered training features, 1 far from them. Its values depend
        on the learned lengthscale, so compare it within one model. For classification
        :meth:`feature_log_density` separates unfamiliar inputs better (design 0006, G3).

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape batch_shape
            The score, in ``[0, 1]``.

        See Also
        --------
        feature_log_density : The better out-of-distribution score of this head.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=4, num_categories=3, num_inducing=10
        ... )
        >>> head.ood_score(head(torch.zeros(2, 4))).detach()  # before training: the prior
        tensor([1., 1.])
        """
        self._check_summary("ood_score")
        p, _ = self._check_params(p)
        return p["ood_score"]

    @_no_autocast
    def feature_log_density(self, p: Params) -> Tensor:
        r"""Return the fitted log density of the features, an out-of-distribution score.

        :math:`\log \sum_k \pi_k N(\phi \mid \hat\mu_k, \hat\Sigma_k)` with the
        maximum-likelihood fit of :meth:`estimate_feature_density_`. Lower means further
        from the training data. Computed in ``eval`` mode; NaN in training mode.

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
        entropy : Read with it, to tell ambiguous inputs from unfamiliar ones.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPClassificationCategorical(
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

    @_no_autocast
    def ood_rank(self, p: Params) -> Tensor:
        r"""Return the share of validation inputs that are more familiar than this one.

        Read more in the :ref:`User Guide <sparse-gp-rank>`.

        The mid-rank of :math:`s = -` ``feature_log_density`` among the quantiles
        :math:`q_i` stored by :meth:`estimate_ood_reference_`,
        :math:`\tfrac12 (\mathrm{mean}_i [s > q_i] + \mathrm{mean}_i [s \ge q_i])`, in
        ``[0, 1]``: about 0.5 for a typical validation input, 1 for an input less likely
        under the fitted density than all of them. Unlike the density its thresholds mean
        the same for every model: 0.99 flags the inputs more unfamiliar than 99 % of
        validation inputs. Computed in ``eval`` mode; NaN in training mode.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head in ``eval`` mode.

        Returns
        -------
        Tensor of shape batch_shape
            The rank, in ``[0, 1]``.

        Raises
        ------
        ValueError
            If :meth:`estimate_ood_reference_` has not run; the message says so.

        See Also
        --------
        feature_log_density : The raw score that is ranked.
        entropy : Read with it, to tell ambiguous inputs from unfamiliar ones.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPClassificationCategorical(
        ...     in_features=2, num_categories=2
        ... ).eval()
        >>> x, y = torch.randn(200, 2), torch.arange(200) % 2
        >>> head = head.estimate_feature_density_([(x, y)])
        >>> head = head.estimate_ood_reference_(torch.randn(100, 2))
        >>> head.ood_rank(head(torch.full((1, 2), 50.0))).detach()  # far: above all
        tensor([1.])
        """
        self._check_summary("ood_rank")
        p, _ = self._check_params(p)
        return p["ood_rank"]

    # ------------------------------------------------------------------ hooks

    def _in_support(self, y: Tensor) -> Tensor:
        return self._cat._in_support(y)

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        return self._cat._log_prob({"logits": self._mean_field_logits(p)}, y)

    def _train_nll(self, p: Params, y: Tensor) -> Tensor:
        logits, var = p["logits"], p["epistemic_scale"] ** 2
        ce = -self._cat._log_prob({"logits": logits}, y)
        if self._expected_nll == "jensen":  # a constructor argument, not a tensor value
            return ce + 0.5 * var
        probs = torch.softmax(logits, -1)
        return ce + 0.5 * var * (probs * (1 - probs)).sum(-1)

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        raise _no_order(type(self).__name__, "cdf")

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        raise _no_order(type(self).__name__, "quantiles")

    def _safe_value(self, p: Params) -> Tensor:
        return torch.zeros_like(p["epistemic_scale"])

    def _noise_tail(self, part: str) -> tuple[int, ...]:
        return (self.num_categories,) if part == "eps" else ()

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

    def _summary_hint(self, name: str) -> str:
        if name == "ood_rank" and not self.density_estimated:
            return (
                "; call head.estimate_feature_density_([(features, labels)]) on the training "
                "features, then head.estimate_ood_reference_(backbone(x_val)) on validation "
                "features first"
            )
        return self._density_hint(name) + self._rank_hint(name)

    # ------------------------------------------------------------------ checks (D9)

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        return [] if bool(self.inducing_initialised) else [self._not_initialised_message()]

    def _export_warnings(self, p: Params, summaries: Sequence[str]) -> list[str]:
        messages = self._gp_export_warnings()
        M, K = self.num_inducing, self.num_categories
        if M < 2 * K:
            messages.append(
                f"{self._call_repr()}: num_inducing={M} < 2 * num_categories = {2 * K}, so "
                "some classes have no inducing point near their features, their logits stay "
                "near the prior there and their training inputs look unfamiliar; build the "
                f"head with num_inducing >= {2 * K}"
            )
        return messages
