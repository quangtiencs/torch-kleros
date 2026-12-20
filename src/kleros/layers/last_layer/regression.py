"""Variational Bayesian last layers for regression (design 0002)."""

import math
from collections.abc import Callable, Iterable, Sequence
from statistics import NormalDist

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import ParamSpec, _no_autocast
from kleros.layers.heads._location_scale import _LocationScaleHead, _MarginalRisk
from kleros.layers.heads.normal import standard_normal
from kleros.layers.heads.student_t import IndependentStudentT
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
from kleros.layers.last_layer._fit import check_fit_args, fit_regression, fit_sparse_gp
from kleros.layers.last_layer._gp import _SparseGP, check_kernel, check_num_inducing

__all__ = [
    "SparseGPRegressionNormal",
    "VariationalRegressionNormal",
    "VariationalRegressionStudentT",
]


class _RegressionOutputs(_LastLayerHead):
    """Distribution parameters and summaries shared by the regression last layers.

    ``loc``, ``noise_scale`` and ``epistemic_scale`` in original units; the predictive
    scale is ``sqrt(noise_scale^2 + epistemic_scale^2)``. Subclasses own ``noise_rho``,
    the unconstrained noise standard deviation per output in standardised units.
    """

    has_rsample = True
    noise_rho: nn.Parameter

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc``, ``noise_scale`` and ``epistemic_scale``, each of shape ``event_shape``.

        ``loc`` has role ``"location"``; ``noise_scale`` (the aleatoric standard deviation)
        and ``epistemic_scale`` (the standard deviation of ``loc`` under the posterior) have
        role ``"scale"``. The head computes them from the features, so there is no raw
        layout.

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
        >>> list(kleros.layers.VariationalRegressionNormal(in_features=4).param_specs())
        ['loc', 'noise_scale', 'epistemic_scale']
        """
        e = self.event_shape
        return {
            "loc": ParamSpec(e, "real", role="location"),
            "noise_scale": ParamSpec(e, "positive", role="scale"),
            "epistemic_scale": ParamSpec(e, "positive", role="scale"),
        }

    def _noise(self) -> Tensor:
        """Return the noise standard deviation in standardised units, ``[E]``."""
        return F.softplus(self.noise_rho) + self.min_positive

    # ------------------------------------------------------------------ summaries

    def _predictive_scale(self, p: Params) -> Tensor:
        return torch.sqrt(p["noise_scale"] ** 2 + p["epistemic_scale"] ** 2)

    def default_quantiles(self) -> tuple[float, ...]:
        """Return ``(0.05, 0.5, 0.9)``, served as ``p5``, ``p50`` and ``p90``.

        The exporters name each level as SPEC §14 states and serve it next to the summaries.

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
        >>> kleros.layers.VariationalRegressionNormal(in_features=4).default_quantiles()
        (0.05, 0.5, 0.9)
        """
        return (0.05, 0.5, 0.9)

    @_no_autocast
    def noise_stddev(self, p: Params) -> Tensor:
        """Return the aleatoric standard deviation, ``noise_scale``, in original units.

        The spread of the targets around the regression function: it does not shrink with
        more data.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            The noise standard deviation.

        See Also
        --------
        epistemic_stddev : The uncertainty about the regression function itself.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.VariationalRegressionNormal(in_features=4, target_scale=2.0)
        >>> head.noise_stddev(head(torch.zeros(1, 4))).detach()
        tensor([2.])
        """
        self._check_summary("noise_stddev")
        p, _ = self._check_params(p)
        return p["noise_scale"]

    @_no_autocast
    def epistemic_stddev(self, p: Params) -> Tensor:
        """Return the epistemic standard deviation, ``epistemic_scale``, in original units.

        The standard deviation of the regression function under the weight posterior. It
        grows away from the training features and shrinks with more data.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

        Returns
        -------
        Tensor of shape (*batch_shape, *event_shape)
            The epistemic standard deviation.

        See Also
        --------
        noise_stddev : The aleatoric part of the predictive spread.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.VariationalRegressionNormal(in_features=4)
        >>> head.epistemic_stddev(head(torch.zeros(1, 4))).detach()  # bias feature: init_scale
        tensor([0.1000])
        """
        self._check_summary("epistemic_stddev")
        p, _ = self._check_params(p)
        return p["epistemic_scale"]


class _RegressionHead(_RegressionOutputs):
    """Shared weights, posterior and bound of the regression last-layer heads.

    ``y_j = w_j^T phi~ + eps_j`` in standardised units, with ``q(w_j)`` Gaussian and the
    noise ``eps_j ~ N(0, sigma_j^2)``. Subclasses provide the predictive family.
    """

    def __init__(
        self,
        *,
        in_features: int,
        event_shape: int | Sequence[int] = (),
        covariance: str = "dense",
        shared_covariance: bool = True,
        bias: bool = True,
        prior_scale: float | None = None,
        bias_prior_scale: float = 1.0,
        init_scale: float = 0.1,
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        name = type(self).__name__
        covariance = check_covariance(name, covariance)
        if not isinstance(shared_covariance, bool):
            raise ValueError(
                f"{name} takes shared_covariance=True or False, got {shared_covariance!r}"
            )
        if not isinstance(bias, bool):
            raise ValueError(f"{name} takes bias=True or False, got {bias!r}")
        super().__init__(
            in_features=in_features,
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )
        D = self.in_features
        self._layer_covariance = covariance
        self._layer_shared = shared_covariance
        self._layer_bias = bias
        self._layer_prior_scale = (
            1 / math.sqrt(D)
            if prior_scale is None
            else check_positive(name, "prior_scale", prior_scale)
        )
        self._layer_prior_scale_arg = prior_scale
        self._layer_bias_prior_scale = check_positive(name, "bias_prior_scale", bias_prior_scale)
        self._layer_init_scale = check_init_scale(name, init_scale)
        E = math.prod(self.event_shape)
        n = D + int(bias)
        count = 1 if shared_covariance else E
        weight = torch.empty(E, D)
        nn.init.kaiming_uniform_(weight, a=math.sqrt(5))  # as nn.Linear
        self.weight_loc = nn.Parameter(weight)
        self.bias_loc = nn.Parameter(torch.zeros(E)) if bias else None
        self.scale_tril_raw = nn.Parameter(raw_factor(count, n, covariance == "dense", init_scale))
        # c_j = exp(gamma_j - mean gamma): one scale per output of the shared covariance.
        self.cov_log_scale = nn.Parameter(torch.zeros(E)) if shared_covariance and E > 1 else None
        start = float(_math.inverse_softplus(torch.tensor(1.0 - min_positive, dtype=torch.float64)))
        self.noise_rho = nn.Parameter(torch.full((E,), start))

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs = super()._signature_kwargs()
        if self._layer_covariance != "dense":
            kwargs["covariance"] = self._layer_covariance
        if not self._layer_shared:
            kwargs["shared_covariance"] = False
        if not self._layer_bias:
            kwargs["bias"] = False
        return kwargs

    def _constructor_kwargs(self) -> dict[str, object]:
        return {
            **super()._constructor_kwargs(),
            "covariance": self._layer_covariance,
            "shared_covariance": self._layer_shared,
            "bias": self._layer_bias,
            "prior_scale": self._layer_prior_scale_arg,
            "bias_prior_scale": self._layer_bias_prior_scale,
            "init_scale": self._layer_init_scale,
        }

    # ------------------------------------------------------------------ posterior

    def _prior_scales(self, dtype: torch.dtype, device: torch.device) -> Tensor:
        s = torch.full((self.in_features + int(self._layer_bias),), self._layer_prior_scale)
        if self._layer_bias:
            s[-1] = self._layer_bias_prior_scale
        return s.to(dtype=dtype, device=device)

    def _scales(self) -> Tensor:
        """Return ``c_j`` of the shared covariance, ``[E]`` (1 per output otherwise)."""
        if self.cov_log_scale is None:
            return torch.ones_like(self.noise_rho)
        g = self.cov_log_scale
        return torch.exp(g - g.mean())

    def _factor(self) -> Tensor:
        n = self.in_features + int(self._layer_bias)
        return factor_of(self.scale_tril_raw, n, self._layer_covariance == "dense")

    def _unit_params(self, raw: Tensor) -> Params:
        dtype = raw.dtype
        E = self.noise_rho.shape[0]
        loc = raw @ self.weight_loc.to(dtype).T
        u = raw * self._layer_prior_scale
        if self.bias_loc is not None:
            loc = loc + self.bias_loc.to(dtype)
            u = torch.cat([u, u.new_full(u.shape[:-1] + (1,), self._layer_bias_prior_scale)], -1)
        q = quadratic(u, self._factor().to(dtype), self._layer_covariance == "dense")
        # Shared: q is [..., 1] and the outputs scale it by c_j; per output: q is [..., E].
        epi2 = q * self._scales().to(dtype) if self._layer_shared else q
        epi = torch.sqrt(epi2 + torch.finfo(dtype).tiny)
        noise = self._noise().to(dtype).expand(loc.shape)
        shape = raw.shape[:-1] + self.event_shape
        assert loc.shape[-1] == E
        return {
            "loc": loc.reshape(shape),
            "noise_scale": noise.reshape(shape),
            "epistemic_scale": epi.reshape(shape),
        }

    def _weight_kl(self) -> Tensor:
        """``KL(q(w) || p(w))`` of the weights, centred (design 0002, section 3)."""
        dtype = torch.promote_types(self.weight_loc.dtype, torch.float32)
        dense = self._layer_covariance == "dense"
        factor = self._factor().to(dtype)
        if self._layer_shared:
            scale = self._scales().to(dtype)[None]  # [1, E]
        else:
            scale = torch.ones(factor.shape[0], 1, dtype=dtype, device=factor.device)
        total = factor_kl(factor, dense, scale)
        mean = (self.weight_loc.to(dtype) / self._layer_prior_scale).pow(2).sum()
        if self.bias_loc is not None:
            mean = mean + (self.bias_loc.to(dtype) / self._layer_bias_prior_scale).pow(2).sum()
        return total + 0.5 * mean

    def _posterior_kl(self) -> Tensor:
        return self._weight_kl()

    # ------------------------------------------------------------------ checks

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        # W1: bound ||s * phi~|| from the epistemic scale and the singular values of L~.
        e = len(self.event_shape)
        rows = observed.reshape(observed.shape[: observed.ndim - e] + (-1,)).any(-1)
        if not bool(rows.any()):
            return []
        dtype = p["epistemic_scale"].dtype
        scale = self.target_scale.to(dtype=dtype, device=p["epistemic_scale"].device)
        epi = (p["epistemic_scale"] / scale).reshape(rows.shape + (-1,))[rows]  # [n, E]
        lo, hi = singular_range(
            self._factor().detach().to(dtype), self._layer_covariance == "dense"
        )
        c = self._scales().detach().to(dtype).sqrt() if self._layer_shared else 1.0
        if self._layer_shared:
            lo, hi = lo * c, hi * c  # one factor scaled per output: [E]
        return self._prior_spread_message((epi / hi).flatten(), (epi / lo).flatten())


class _NormalPredictive(_MarginalRisk):
    """The Normal predictive ``N(loc, sqrt(noise_scale^2 + epistemic_scale^2))``.

    Mixed into regression last layers whose epistemic term is Gaussian: the training loss
    is the exact negative expected log likelihood. Its entropy and tail risk are those of
    the predictive normal (design 0027).
    """

    has_entropy = True
    _predictive_scale: Callable[[Params], Tensor]

    def _entropy(self, p: Params) -> Tensor:
        return torch.log(self._predictive_scale(p)) + 0.5 * (1 + math.log(2 * math.pi))

    def _marginal(self, p: Params) -> tuple[Tensor, Tensor]:
        return p["loc"], self._predictive_scale(p)

    @property
    def _standard_head(self) -> _LocationScaleHead:
        return standard_normal()

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        scale = self._predictive_scale(p)
        return _math.normal_log_pdf((y - p["loc"]) / scale) - torch.log(scale)

    def _train_nll(self, p: Params, y: Tensor) -> Tensor:
        noise = p["noise_scale"]
        ratio = p["epistemic_scale"] / noise
        return (
            -_math.normal_log_pdf((y - p["loc"]) / noise) + torch.log(noise) + 0.5 * ratio * ratio
        )

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        return _math.ndtr((y - p["loc"]) / self._predictive_scale(p))

    def _mean(self, p: Params) -> Tensor:
        return p["loc"]

    def _stddev(self, p: Params) -> Tensor:
        return self._predictive_scale(p)

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"]
        z = torch.tensor(
            [NormalDist().inv_cdf(q) for q in levels], dtype=loc.dtype, device=loc.device
        )
        return loc[..., None] + self._predictive_scale(p)[..., None] * z

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return p["loc"] + self._predictive_scale(p) * noise

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.Normal(p["loc"], self._predictive_scale(p))


class VariationalRegressionNormal(_NormalPredictive, _RegressionHead):
    r"""Variational Bayesian last layer for regression, with a Normal predictive.

    Owns the last linear layer of the network and keeps a Gaussian posterior over its
    weights. It maps the features to the predictive mean, the noise scale and the
    epistemic scale in closed form, so training needs no weight sampling and an exported
    graph carries the epistemic uncertainty deterministically.

    Read more in the :ref:`User Guide <last-layer>`.

    Parameters
    ----------
    in_features : int
        Number of features of the layer below. ``input_size`` equals it.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    covariance : {"dense", "diagonal"}, default="dense"
        Posterior covariance of a weight row: a full Cholesky factor, or a diagonal.
    shared_covariance : bool, default=True
        One covariance for all outputs, scaled by a learned factor per output, or one
        covariance per output (``E·D²/2`` weights).
    bias : bool, default=True
        Whether the layer has a bias, with a Gaussian posterior like the weights.
    prior_scale : float, default=None
        Standard deviation of the prior of each weight, in standardised units. ``None``
        means ``1/sqrt(in_features)``, which assumes features of order 1 each. Behind
        :class:`RandomFourierFeatures`, whose outputs have norm 1, pass 1.0.
    bias_prior_scale : float, default=1.0
        Standard deviation of the prior of the bias, in standardised units.
    init_scale : float, default=0.1
        Initial posterior standard deviation, as a fraction of the prior's.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``noise_scale``, relative to ``target_scale``.

    Attributes
    ----------
    in_features : int
        Number of features the head expects.
    input_size : int
        Equal to ``in_features``.
    weight_loc : torch.nn.Parameter of shape (prod(event_shape), in_features)
        Posterior mean of the weights, in standardised units.
    bias_loc : torch.nn.Parameter of shape (prod(event_shape),) or None
        Posterior mean of the bias.
    sampling : bool
        Always ``False``: the head never samples its weights.

    Raises
    ------
    ValueError
        If ``in_features`` is not a positive int, ``covariance`` is unknown, a scale is not
        positive and finite, or ``init_scale`` is not in ``(0, 1]``.

    See Also
    --------
    VariationalRegressionStudentT : Integrates over the noise level too; for few samples.
    BayesianLinear : Samples its weights; exported graphs keep only the posterior mean.
    IndependentNormal : The same predictive family without epistemic uncertainty.

    Notes
    -----
    In standardised units, ``y_j = w_j^T \tilde\phi + \varepsilon_j`` with
    :math:`\tilde\phi = (\phi, 1)`, :math:`\varepsilon_j \sim N(0, \sigma_j^2)`, the prior
    :math:`w \sim N(0, D_s^2)` and the posterior

    .. math::

        q(w_j) = N(m_j, c_j D_s \tilde L \tilde L^\top D_s),

    with :math:`\tilde L` lower triangular and unit-free (:math:`\tilde L = I` is the
    prior), shared by the outputs with a learned :math:`c_j`, or one per output with
    :math:`c_j = 1`. The distribution parameters are ``loc`` :math:`= m_j^\top\tilde\phi`,
    ``noise_scale`` :math:`= \sigma_j` and ``epistemic_scale``
    :math:`= \sqrt{c_j} \|\tilde L^\top (s \odot \tilde\phi)\|`, all in original units.
    The predictive distribution, used by ``log_prob``, ``cdf``, quantiles, sampling and
    serving, is

    .. math::

        p(y \mid x) = N\left(y \mid \mu, \sqrt{\sigma^2 + e^2}\right),

    with :math:`\mu` = ``loc`` and :math:`e` = ``epistemic_scale``. Training minimises
    ``train_nll``, the exact negative expected log likelihood
    :math:`-\log N(y \mid \mu, \sigma) + \tfrac12 e^2/\sigma^2`, plus the centred KL
    divergence of :meth:`kl` divided by the training set size; use
    :class:`~kleros.losses.ELBOLoss`, because :class:`~kleros.losses.NLLLoss` refuses
    Bayesian heads. The mean is ``loc`` and the standard deviation the predictive scale.
    Quantiles are closed form. ``rsample`` is available. The cost per sample is
    :math:`O(D^2)` for a dense covariance and :math:`O(D)` for a diagonal one. This is the
    regression of variational Bayesian last layers [1]_, with a centred KL divergence, a
    whitened covariance and per-output scales (design 0002). The head evaluation rates its
    convergence "slow" because its excess test NLL starts at 0.08 nats, near the noise of the
    measurement; after 2000 steps it is 0.004 nats, below that of
    :class:`IndependentNormal` (see :ref:`evaluation`).

    The entropy, expected excess and conditional values at risk are those of the
    predictive normal, as in :class:`IndependentNormal` with the predictive scale.

    References
    ----------
    .. [1] Harrison, J., Willes, J. and Snoek, J. (2024). Variational Bayesian last
       layers. :arxiv:`2404.11599`.

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.VariationalRegressionNormal(in_features=16, event_shape=1)
    >>> model = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), head)
    >>> loss_fn = kleros.losses.ELBOLoss(head, model, num_train=100)
    >>> params = model(torch.randn(8, 3))
    >>> sorted(params)
    ['epistemic_scale', 'loc', 'noise_scale']
    >>> loss_fn(params, torch.randn(8, 1)).shape
    torch.Size([])
    """

    def supported_summaries(self) -> tuple[str, ...]:
        """Return ``("mean", "stddev", "noise_stddev", "epistemic_stddev")``.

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
        >>> kleros.layers.VariationalRegressionNormal(in_features=4).supported_summaries()
        ('mean', 'stddev', 'noise_stddev', 'epistemic_stddev', 'entropy')
        """
        return ("mean", "stddev", "noise_stddev", "epistemic_stddev") + self._entropy_summary()

    def fit_posterior_(
        self,
        batches: Iterable[tuple[Tensor, ...]],
        *,
        num_train: int | None = None,
        kl_weight: float = 1.0,
        fit_noise: bool = False,
    ) -> "VariationalRegressionNormal":
        r"""Set the posterior to the optimum of the bound for fixed features, in place.

        Read more in the :ref:`User Guide <last-layer-fit>`.

        For fixed features and noise levels, the bound that
        :class:`~kleros.losses.ELBOLoss` maximises is maximised by the posterior of
        Bayesian linear regression, with the prior scaled by ``kl_weight`` [1]_: one
        natural-gradient step of size 1 [2]_. This method accumulates the sufficient
        statistics of ``batches`` in float64 on the CPU, solves for that posterior and
        writes it into ``weight_loc``, ``bias_loc``, ``scale_tril_raw`` and
        ``cov_log_scale``. With ``fit_noise=True`` it also sets ``noise_rho``, alternating
        with the posterior until both stop moving (EM). It adds no parameter, changes
        nothing else and keeps nothing between calls.

        Call it after training, with the layers below in ``eval`` mode, on the training
        features; skipping it is safe. When the features are fixed (a
        :class:`RandomFourierFeatures` layer, a frozen backbone), call it in place of
        training the head, which Adam does slowly. Call it again whenever the layers
        below change.

        Parameters
        ----------
        batches : iterable of tuple of Tensor
            Pairs ``(features, y)`` or triples ``(features, y, mask)``: features of shape
            ``(*batch_shape, in_features)``, targets of shape
            ``(*batch_shape, *event_shape)`` in original units, and a bool mask of shape
            ``batch_shape`` or ``(*batch_shape, *event_shape)``, ``True`` = observed, as
            the loss takes it. For example ``[(backbone(x), y)]`` or a generator over a
            data loader. Masked targets may be NaN.
        num_train : int, default=None
            ``num_train`` of the :class:`~kleros.losses.ELBOLoss` whose bound is
            maximised. ``None`` means the number of rows of ``batches``; pass the training
            set size when ``batches`` holds a sample of it.
        kl_weight : float, default=1.0
            ``kl_weight`` of that loss, ``> 0``.
        fit_noise : bool, default=False
            Also set the noise level. On the training features of a backbone trained with
            the head, it shrinks the noise below its true value; use it for fixed
            features, or after short training.

        Returns
        -------
        VariationalRegressionNormal
            The head itself.

        Raises
        ------
        ValueError
            If a batch is not a pair or a triple of tensors of matching shapes, an observed
            target is not finite, ``batches`` has no row, ``num_train``, ``kl_weight`` or
            ``fit_noise`` is invalid, or the posterior is narrower than the head can store
            (a conditional standard deviation, a diagonal entry of the Cholesky factor of
            the covariance, below ``2e-6`` times the prior's).
        TypeError
            If ``mask`` is not a bool tensor.

        See Also
        --------
        kleros.losses.ELBOLoss : The bound this method maximises.
        SparseGPRegressionNormal.fit_posterior_ : The same for the sparse GP head.

        Notes
        -----
        With the whitened features :math:`u = s \odot \tilde\phi` and, for output
        :math:`j`, the sums :math:`G_j = \sum u u^\top` and :math:`b_j = \sum u \tilde y_j`
        over its observed rows, scaled by ``num_train`` over the number of rows, the
        optimum per output is

        .. math::

            q(v_j) = N\left(A_j^{-1} \frac{b_j}{\beta \sigma_j^2},\; A_j^{-1}\right),
            \qquad A_j = \frac{G_j}{\beta \sigma_j^2} + I,

        with :math:`w_j = s \odot v_j` and :math:`\beta` = ``kl_weight``. A diagonal
        covariance takes :math:`1 / \operatorname{diag} A_j`. With
        ``shared_covariance=True`` the covariances are :math:`c_j S` with
        :math:`S^{-1} = \frac1E \sum_j c_j A_j` and :math:`c_j = n / \operatorname{tr}(S
        A_j)`, the optimum within that family, found by a fixed point; it is the exact
        posterior when the noise levels are equal. The covariance factor comes from the
        Cholesky factor of the precision, never from an inverse, which fails for nearly
        collinear features. The cost is :math:`O(N n^2)` for the statistics and
        :math:`O(E n^3)` for the solve, with :math:`n` = ``in_features + 1``. Targets are
        standardised with the head's statistics; per-row statistics passed to ``forward``
        and per-sample weights are not supported.

        References
        ----------
        .. [1] C. E. Rasmussen and C. K. I. Williams, "Gaussian Processes for Machine
           Learning", MIT Press, 2006, §2.1.1. :doi:`10.7551/mitpress/3206.001.0001`
        .. [2] H. Salimbeni, S. Eleftheriadis and J. Hensman, "Natural gradients in
           practice: non-conjugate variational inference in Gaussian process models",
           AISTATS 2018. :arxiv:`1803.09151`

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> _ = torch.manual_seed(0)
        >>> phi = torch.randn(500, 3)
        >>> y = phi @ torch.tensor([1.0, -2.0, 0.5]) + 0.1 * torch.randn(500)
        >>> head = kleros.layers.VariationalRegressionNormal(in_features=3)
        >>> head = head.fit_posterior_([(phi, y)], fit_noise=True)
        >>> head.weight_loc.detach().round(decimals=1)
        tensor([[ 1.0000, -2.0000,  0.5000]])
        >>> round(float(head.noise_stddev(head(phi)).detach()[0]), 1)
        0.1
        """
        check_fit_args(type(self).__name__, num_train, kl_weight, fit_noise)
        fit_regression(self, batches, num_train, float(kl_weight), fit_noise)
        return self


class VariationalRegressionStudentT(_MarginalRisk, _RegressionHead):
    r"""Variational Bayesian last layer for regression, with a Student-t predictive.

    As :class:`VariationalRegressionNormal`, with a Gamma posterior over the noise
    precision as well: the predictive integrates over the noise level, which widens its
    tails when the data are few. Its degrees of freedom follow from the training set size.

    Read more in the :ref:`User Guide <last-layer>`.

    Parameters
    ----------
    in_features : int
        Number of features of the layer below. ``input_size`` equals it.
    num_train : int
        Number of training samples: the ``num_train`` of :class:`~kleros.losses.ELBOLoss`.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample.
    kl_weight : float, default=1.0
        The ``kl_weight`` of :class:`~kleros.losses.ELBOLoss`.
    noise_prior_concentration, noise_prior_rate : float, default=1.0 and 0.01
        Shape :math:`a_0` and rate :math:`b_0` of the Gamma prior of the noise precision,
        in standardised units.
    covariance : {"dense", "diagonal"}, default="dense"
        Posterior covariance of a weight row: a full Cholesky factor, or a diagonal.
    shared_covariance : bool, default=True
        One covariance for all outputs, scaled by a learned factor per output, or one
        covariance per output.
    bias : bool, default=True
        Whether the layer has a bias, with a Gaussian posterior like the weights.
    prior_scale : float, default=None
        Standard deviation of the prior of each weight, in standardised units. ``None``
        means ``1/sqrt(in_features)``, which assumes features of order 1 each. Behind
        :class:`RandomFourierFeatures`, whose outputs have norm 1, pass 1.0.
    bias_prior_scale : float, default=1.0
        Standard deviation of the prior of the bias, in standardised units.
    init_scale : float, default=0.1
        Initial posterior standard deviation, as a fraction of the prior's.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``noise_scale``, relative to ``target_scale``.

    Attributes
    ----------
    df : float
        Degrees of freedom of the predictive, :math:`2 a_0 + n / w` for ``num_train``
        :math:`n` and ``kl_weight`` :math:`w`.
    in_features : int
        Number of features the head expects.
    input_size : int
        Equal to ``in_features``.
    sampling : bool
        Always ``False``: the head never samples its weights.

    Raises
    ------
    ValueError
        If ``num_train`` is not a positive int, ``kl_weight`` or a noise prior parameter is
        not positive and finite, or an argument of
        :class:`VariationalRegressionNormal` is invalid.

    See Also
    --------
    VariationalRegressionNormal : The same weights with a point estimate of the noise.
    IndependentStudentT : Heavy-tailed noise with a fixed ``df``, without epistemic part.

    Notes
    -----
    The noise precision :math:`\tau_j = 1/\sigma_j^2` has the prior
    :math:`\mathrm{Gamma}(a_0, b_0)` and the mean-field posterior
    :math:`q(\tau_j) = \mathrm{Gamma}(\alpha, \alpha \sigma_j^2)`, independent of the
    weights. Its shape is fixed at the closed-form optimum
    :math:`\alpha = a_0 + n / (2 w)` of the evidence lower bound, which does not depend on
    the data, and ``noise_scale`` :math:`= \sigma_j = 1/\sqrt{E[\tau_j]}` is learned. The
    weights, ``train_nll`` and :meth:`kl` are those of :class:`VariationalRegressionNormal`,
    up to a constant, plus the KL divergence of the Gamma posterior,
    :math:`a_0 \log\sigma_j^2 + b_0/\sigma_j^2` plus a constant. The predictive
    :math:`\int N(y \mid \mu, e^2 + 1/\tau) q(\tau)\, d\tau` is approximated by

    .. math::

        p(y \mid x) = t_{2\alpha}\left(y \mid \mu, \sqrt{\sigma^2 + e^2}\right),

    exact when :math:`e = 0` and as :math:`\alpha \to \infty`; on the tutorial task of [1]_
    its NLL is within 0.01 nats of the exact mixture (design 0002, E3). Far from the data,
    where :math:`e \gg \sigma`, its tails are heavier than the mixture's. ``df`` grows with
    the training set: with thousands of samples the predictive is a normal one, so this
    head pays off for small data sets. For heavy-tailed noise, use
    :class:`IndependentStudentT`. ``mean`` exists for ``df > 1`` and ``stddev`` for
    ``df > 2``. Quantiles are closed form (the ``df`` is a constant). ``rsample`` is
    available. :class:`~kleros.losses.ELBOLoss` checks that its ``num_train`` and
    ``kl_weight`` match. The entropy, expected excess and conditional values at risk are
    those of the predictive Student's t, as in :class:`IndependentStudentT` with the
    predictive scale; the last two for ``df > 1``.

    References
    ----------
    .. [1] Harrison, J., Willes, J. and Snoek, J. (2024). Variational Bayesian last
       layers. :arxiv:`2404.11599`.

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.VariationalRegressionStudentT(in_features=16, num_train=40)
    >>> head.df
    42.0
    >>> model = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), head)
    >>> loss_fn = kleros.losses.ELBOLoss(head, model, num_train=40)
    >>> loss_fn(model(torch.randn(8, 3)), torch.randn(8)).shape
    torch.Size([])
    """

    has_entropy = True
    _t: IndependentStudentT  # the standard Student-t formulas; not a submodule

    def __init__(
        self,
        *,
        in_features: int,
        num_train: int,
        event_shape: int | Sequence[int] = (),
        kl_weight: float = 1.0,
        noise_prior_concentration: float = 1.0,
        noise_prior_rate: float = 0.01,
        covariance: str = "dense",
        shared_covariance: bool = True,
        bias: bool = True,
        prior_scale: float | None = None,
        bias_prior_scale: float = 1.0,
        init_scale: float = 0.1,
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        name = type(self).__name__
        if isinstance(num_train, bool) or not isinstance(num_train, int) or num_train < 1:
            raise ValueError(
                f"{name} needs an int num_train >= 1, the num_train of ELBOLoss, got {num_train!r}"
            )
        self.num_train = num_train
        self.kl_weight = check_positive(name, "kl_weight", kl_weight)
        a0 = check_positive(name, "noise_prior_concentration", noise_prior_concentration)
        b0 = check_positive(name, "noise_prior_rate", noise_prior_rate)
        self._a0, self._b0 = a0, b0
        alpha = a0 + num_train / (2 * self.kl_weight)
        self.df = 2 * alpha
        digamma = float(torch.digamma(torch.tensor(alpha, dtype=torch.float64)))
        # -E[log tau] = -(digamma(alpha) - log alpha) - log(1/sigma^2): the first part is
        # constant. The Gamma KL is a0 log sigma^2 + b0 / sigma^2 plus a constant.
        self._nll_const = -0.5 * (digamma - math.log(alpha))
        self._gamma_kl_const = (
            (alpha - a0) * digamma
            - math.lgamma(alpha)
            + math.lgamma(a0)
            + a0 * math.log(alpha)
            - a0 * math.log(b0)
            - alpha
        )
        super().__init__(
            in_features=in_features,
            event_shape=event_shape,
            covariance=covariance,
            shared_covariance=shared_covariance,
            bias=bias,
            prior_scale=prior_scale,
            bias_prior_scale=bias_prior_scale,
            init_scale=init_scale,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )
        # The standard Student-t formulas; not a submodule.
        object.__setattr__(self, "_t", IndependentStudentT(df=self.df))

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs = super()._signature_kwargs()
        kwargs["num_train"] = self.num_train
        if self.kl_weight != 1.0:
            kwargs["kl_weight"] = self.kl_weight
        return kwargs

    def _constructor_kwargs(self) -> dict[str, object]:
        return {
            **super()._constructor_kwargs(),
            "num_train": self.num_train,
            "kl_weight": self.kl_weight,
            "noise_prior_concentration": self._a0,
            "noise_prior_rate": self._b0,
        }

    def _check_elbo(self, num_train: int, kl_weight: float) -> None:
        if num_train != self.num_train or kl_weight != self.kl_weight:
            raise ValueError(
                f"{self._call_repr()} fixes its noise shape from num_train={self.num_train} "
                f"and kl_weight={self.kl_weight:g}, but ELBOLoss got num_train={num_train} and "
                f"kl_weight={kl_weight:g}; pass the same values to both"
            )

    def supported_summaries(self) -> tuple[str, ...]:
        """Return the summaries that exist for this ``df``, and the two scales.

        Each is a head method of that name that takes ``p``; the exporters accept them in
        ``summaries=``.

        Returns
        -------
        tuple of str
            ``"mean"`` for ``df > 1``, ``"stddev"`` for ``df > 2``, then
            ``"noise_stddev"``, ``"epistemic_stddev"`` and ``"entropy"``.

        See Also
        --------
        default_summaries : The summaries served by default.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.VariationalRegressionStudentT(
        ...     in_features=4, num_train=10
        ... ).supported_summaries()
        ('mean', 'stddev', 'noise_stddev', 'epistemic_stddev', 'entropy')
        """
        moments = tuple(n for n, ok in (("mean", self.df > 1), ("stddev", self.df > 2)) if ok)
        return moments + ("noise_stddev", "epistemic_stddev") + self._entropy_summary()

    def default_summaries(self) -> tuple[str, ...]:
        """Return ``("mean",)``, or nothing when the mean does not exist (``df <= 1``).

        These are the outputs of ``export_onnx`` and ``export_pt2`` when ``summaries=None``.

        Returns
        -------
        tuple of str
            Names among :meth:`supported_summaries`.

        See Also
        --------
        default_quantiles : The quantile levels served by default.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.VariationalRegressionStudentT(
        ...     in_features=4, num_train=10
        ... ).default_summaries()
        ('mean',)
        """
        return ("mean",) if self.df > 1 else ()

    def fit_posterior_(
        self,
        batches: Iterable[tuple[Tensor, ...]],
        *,
        fit_noise: bool = False,
    ) -> "VariationalRegressionStudentT":
        r"""Set the posterior to the optimum of the bound for fixed features, in place.

        Read more in the :ref:`User Guide <last-layer-fit>`.

        For a fixed noise level, the bound that :class:`~kleros.losses.ELBOLoss` maximises
        is, in the weights, that of :class:`VariationalRegressionNormal` plus a constant,
        so its optimum is the same posterior of Bayesian linear regression. With
        ``fit_noise=True`` the noise level alternates with the weights until both stop
        moving: coordinate ascent on the bound, or variational EM [1]_, whose update of the
        Gamma posterior of the noise precision is closed form. The method accumulates the
        sufficient statistics of ``batches`` in float64 on the CPU in one pass and writes
        ``weight_loc``, ``bias_loc``, ``scale_tril_raw`` and ``cov_log_scale``, and
        ``noise_rho`` with ``fit_noise=True``. It adds no parameter, changes nothing else
        and keeps nothing between calls. The bound is that of the head's own ``num_train``
        and ``kl_weight``, which the loss checks.

        Call it after training, with the layers below in ``eval`` mode, on the training
        features; skipping it is safe. When the features are fixed (a
        :class:`RandomFourierFeatures` layer, a frozen backbone), call it with
        ``fit_noise=True`` in place of training the head. Call it again whenever the
        layers below change.

        Parameters
        ----------
        batches : iterable of tuple of Tensor
            Pairs ``(features, y)`` or triples ``(features, y, mask)``: features of shape
            ``(*batch_shape, in_features)``, targets of shape
            ``(*batch_shape, *event_shape)`` in original units, and a bool mask of shape
            ``batch_shape`` or ``(*batch_shape, *event_shape)``, ``True`` = observed, as
            the loss takes it. For example ``[(backbone(x), y)]`` or a generator over a
            data loader. Masked targets may be NaN. When ``batches`` holds fewer rows
            than ``num_train``, the statistics are scaled up to ``num_train``.
        fit_noise : bool, default=False
            Also set the noise level. On the training features of a backbone trained with
            the head, it shrinks the noise below its true value; use it for fixed
            features, or after short training.

        Returns
        -------
        VariationalRegressionStudentT
            The head itself.

        Raises
        ------
        ValueError
            If a batch is not a pair or a triple of tensors of matching shapes, an observed
            target is not finite, ``batches`` has no row, ``fit_noise`` is not a bool, or
            the posterior is narrower than the head can store (a conditional standard
            deviation, a diagonal entry of the Cholesky factor of the covariance, below
            ``2e-6`` times the prior's).
        TypeError
            If ``mask`` is not a bool tensor.

        See Also
        --------
        VariationalRegressionNormal.fit_posterior_ : The same weights, with
            ``num_train`` and ``kl_weight`` as arguments.
        kleros.losses.ELBOLoss : The bound this method maximises.

        Notes
        -----
        The weights are fitted as by
        :meth:`VariationalRegressionNormal.fit_posterior_`. The posterior of the noise
        precision of output :math:`j` is :math:`\mathrm{Gamma}(\alpha, \alpha
        \sigma_j^2)` with :math:`\alpha` fixed by the constructor, and the optimum of the
        bound in :math:`\sigma_j` is

        .. math::

            \sigma_j^2 = \frac{R_j + 2 \beta b_0}{n_j + 2 \beta a_0},

        with :math:`R_j` the expected sum of squared standardised residuals under the
        posterior of the weights and :math:`n_j` the number of observed rows, both scaled
        to ``num_train``, and :math:`\beta` = ``kl_weight``. This is the exact
        coordinate-ascent update: the rate :math:`b_0 + R_j / (2\beta)` that it gives
        equals :math:`\alpha \sigma_j^2`, so the head's family holds the optimum.

        References
        ----------
        .. [1] C. M. Bishop, "Pattern Recognition and Machine Learning", Springer, 2006,
           §10.1.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> _ = torch.manual_seed(0)
        >>> phi = torch.randn(500, 3)
        >>> y = phi @ torch.tensor([1.0, -2.0, 0.5]) + 0.1 * torch.randn(500)
        >>> head = kleros.layers.VariationalRegressionStudentT(in_features=3, num_train=500)
        >>> head = head.fit_posterior_([(phi, y)], fit_noise=True)
        >>> head.weight_loc.detach().round(decimals=1)
        tensor([[ 1.0000, -2.0000,  0.5000]])
        >>> round(float(head.noise_stddev(head(phi)).detach()[0]), 1)
        0.1
        """
        check_fit_args(type(self).__name__, None, self.kl_weight, fit_noise)
        fit_regression(
            self, batches, self.num_train, self.kl_weight, fit_noise, (self._a0, self._b0)
        )
        return self

    def _z(self, p: Params, y: Tensor) -> tuple[Tensor, Tensor]:
        scale = self._predictive_scale(p)
        return (y - p["loc"]) / scale, scale

    def _log_prob(self, p: Params, y: Tensor) -> Tensor:
        z, scale = self._z(p, y)
        return self._t._standard_log_prob(z) - torch.log(scale)

    def _train_nll(self, p: Params, y: Tensor) -> Tensor:
        noise = p["noise_scale"]
        ratio = p["epistemic_scale"] / noise
        nll = -_math.normal_log_pdf((y - p["loc"]) / noise) + torch.log(noise)
        return nll + 0.5 * ratio * ratio + self._nll_const

    def _posterior_kl(self) -> Tensor:
        noise = self._noise()
        dtype = torch.promote_types(noise.dtype, torch.float32)
        noise = noise.to(dtype)
        gamma = self._a0 * 2 * torch.log(noise) + self._b0 / (noise * noise) + self._gamma_kl_const
        return self._weight_kl() + gamma.sum()

    def _cdf(self, p: Params, y: Tensor) -> Tensor:
        z, _ = self._z(p, y)
        return self._t._standard_cdf(z)

    def _mean(self, p: Params) -> Tensor:
        return p["loc"]

    def _stddev(self, p: Params) -> Tensor:
        return self._predictive_scale(p) * math.sqrt(self.df / (self.df - 2))

    def _quantiles(self, p: Params, levels: list[float]) -> Tensor:
        loc = p["loc"]
        z = torch.tensor(self._t._standard_quantiles(levels), dtype=loc.dtype, device=loc.device)
        return loc[..., None] + self._predictive_scale(p)[..., None] * z

    def _draw_noise(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | None,
    ) -> Noise:
        return self._t._draw_noise(shape, dtype, device, generator)

    def _transform_noise(self, p: Params, noise: Noise) -> Tensor:
        assert isinstance(noise, Tensor)
        return p["loc"] + self._predictive_scale(p) * noise

    def _to_torch(self, p: Params) -> torch.distributions.Distribution:
        return torch.distributions.StudentT(self.df, p["loc"], self._predictive_scale(p))

    def _entropy(self, p: Params) -> Tensor:
        return torch.log(self._predictive_scale(p)) + self._t._entropy_constant

    def _marginal(self, p: Params) -> tuple[Tensor, Tensor]:
        return p["loc"], self._predictive_scale(p)

    @property
    def _standard_head(self) -> _LocationScaleHead:
        return self._t


class SparseGPRegressionNormal(_SparseGP, _NormalPredictive, _RegressionOutputs):
    r"""Sparse variational Gaussian-process last layer for regression, Normal predictive.

    Replaces the last linear layer of the network by a Gaussian process with an RBF or
    a Matérn kernel on the features, approximated with ``num_inducing`` inducing
    points. Its epistemic uncertainty grows with the distance from the training features in every
    direction, also between clusters of data, and it serves an out-of-distribution score
    in ``[0, 1]`` from the same deterministic forward pass. Pair it with a backbone of
    spectral layers, which keeps distances between inputs in the features.

    Read more in the :ref:`User Guide <sparse-gp>`.

    Parameters
    ----------
    in_features : int
        Number of features of the layer below. ``input_size`` equals it.
    event_shape : int or tuple of int, default=()
        Shape of one target. ``()`` means one scalar target per sample. The outputs share
        the kernel and the variational covariance, so they share one ``ood_score``.
    num_inducing : int, default=50
        Number of inducing points :math:`M`. The cost per sample is :math:`O(M D + M^2)`.
    kernel : {"rbf", "matern32", "matern52"}, default="rbf"
        Correlation of the latent function between two features, as a function of
        their distance. ``"rbf"`` makes the function infinitely differentiable;
        ``"matern52"`` and ``"matern32"`` make it twice and once differentiable, which
        suits functions with kinks. See Notes.
    target_loc, target_scale : float or Tensor of shape event_shape, default=None
        Standardisation statistics. ``None`` means 0 and 1. See
        :meth:`~kleros.layers.DistributionHead.estimate_target_stats_`.
    min_positive : float, default=1e-6
        Floor of ``noise_scale``, relative to ``target_scale``.

    Attributes
    ----------
    in_features : int
        Number of features the head expects.
    input_size : int
        Equal to ``in_features``.
    num_inducing : int
        Number of inducing points.
    inducing_points : torch.nn.Parameter of shape (num_inducing, in_features)
        The inducing points :math:`Z`, in feature space. Set them with
        :meth:`init_inducing_` before training.
    inducing_initialised : Tensor, dtype=bool
        Buffer: whether :meth:`init_inducing_` has run.
    ood_reference : Tensor of shape (1001,) or None
        Buffer: quantiles of ``ood_score`` on validation data, set by
        :meth:`estimate_ood_reference_`; ``None`` before.
    sampling : bool
        Always ``False``: the head never samples.

    Raises
    ------
    ValueError
        If ``in_features`` or ``num_inducing`` is not a positive int, or ``kernel`` is
        not one of the three names.

    Warns
    -----
    UserWarning
        On the first loss and at export, if :meth:`init_inducing_` has not run. At
        export, if the lengthscale exceeds the largest distance between inducing points.

    See Also
    --------
    VariationalRegressionNormal : A Bayesian linear last layer: cheaper, but its
        epistemic term misses inputs between clusters of features.
    SpectralLinear : The backbone layer that keeps the features distance-aware.

    Notes
    -----
    In standardised units, :math:`y_j = f_j(\phi) + \varepsilon_j` with
    :math:`\varepsilon_j \sim N(0, \sigma_j^2)` and independent Gaussian processes
    :math:`f_j \sim GP(c_j, k)` with the kernel
    :math:`k(\phi, \phi') = \sigma_0^2 \rho(\lVert \phi - \phi' \rVert / \ell)`, where
    :math:`\rho` is one of [3]_

    .. math::

        \rho_{\text{rbf}}(r) = e^{-r^2 / 2}, \qquad
        \rho_{3/2}(r) = (1 + \sqrt{3} r) e^{-\sqrt{3} r}, \qquad
        \rho_{5/2}(r) = (1 + \sqrt{5} r + \tfrac53 r^2) e^{-\sqrt{5} r}.

    The Matérn kernels make :math:`K_{ZZ}` better conditioned. In design 0014, on raw
    inputs, ``"rbf"`` fitted a smooth target best and the Matérn kernels a target with
    kinks; behind a spectral backbone ``"matern52"`` had the best test likelihood over
    ten seeds and ``"matern32"`` the most stable one (see the user guide). The
    posterior of the values :math:`u_j = f_j(Z)` at the inducing points is whitened
    [1]_, :math:`u_j = L v_j` with :math:`L L^\top = K_{ZZ}` and
    :math:`q(v_j) = N(m_j, S)`, :math:`S = L_S L_S^\top` shared by the outputs. With
    :math:`a = L^{-1} k(Z, \phi)`,

    .. math::

        \mu_j = c_j + a^\top m_j, \qquad
        \sigma_f^2 = \sigma_0^2 - \lVert a \rVert^2 + \lVert L_S^\top a \rVert^2.

    The distribution parameters are ``loc`` :math:`= \mu_j`, ``noise_scale``
    :math:`= \sigma_j` and ``epistemic_scale`` :math:`= \sigma_f`, in original units, and
    ``ood_score`` :math:`= \min(1, \sigma_f^2 / \sigma_0^2)`: 0 on well-covered training
    features, 1 where only the prior remains. ``ood_rank`` is the mid-rank of ``ood_score``
    among its quantiles on validation data (:meth:`estimate_ood_reference_`; NaN before),
    a score whose thresholds mean the same for every model. The predictive distribution is
    :math:`N(\mu, \sqrt{\sigma^2 + \sigma_f^2})`, as for
    :class:`VariationalRegressionNormal`; ``train_nll`` is the exact negative expected log
    likelihood :math:`-\log N(y \mid \mu, \sigma) + \tfrac12 \sigma_f^2/\sigma^2`, and
    :meth:`kl` the centred :math:`\tfrac{J}{2}(\operatorname{tr} S - M - \log|S|) +
    \tfrac12 \sum_j \lVert m_j \rVert^2`; train with :class:`~kleros.losses.ELBOLoss`. The
    inducing points, :math:`\ell`, :math:`\sigma_0` and the noise are learned by the same
    loss. The mean is ``loc`` and the standard deviation the predictive scale; quantiles
    are closed form; ``rsample`` is available.

    Distances are computed in the expanded form after centring both arguments on the mean
    of the inducing points. :math:`K_{ZZ}` is factorised in float64 with the jitter
    :math:`10^{-6}\sigma_0^2` (float32 and :math:`10^{-4}\sigma_0^2` on MPS, which has no
    float64), and used through its explicit inverse. The Matérn kernels take the square
    root of the squared distance floored at :math:`10^{-30}`, so that their gradient at
    a feature on an inducing point is 0 rather than NaN. ONNX has no Cholesky:
    :func:`~kleros.serving.export_onnx` and :func:`~kleros.serving.export_pt2` compute the
    inverse once and export it as a constant. This is the regression of DUE [2]_ with one
    kernel and one covariance shared by the outputs (design 0006). The entropy, expected
    excess and conditional values at risk are those of the predictive normal.

    References
    ----------
    .. [1] J. Hensman, A. Matthews and Z. Ghahramani, "Scalable variational Gaussian
       process classification", AISTATS 2015. :arxiv:`1411.2005`
    .. [2] J. van Amersfoort, L. Smith, A. Jesson, O. Key and Y. Gal, "On feature
       collapse and deep kernel learning for single forward pass uncertainty", 2021.
       :arxiv:`2102.11409`
    .. [3] C. E. Rasmussen and C. K. I. Williams, "Gaussian Processes for Machine
       Learning", MIT Press, 2006, §4.2.1. :doi:`10.7551/mitpress/3206.001.0001`

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> torch.manual_seed(0)  # doctest: +ELLIPSIS
    <torch._C.Generator object at ...>
    >>> x, y = torch.randn(200, 3), torch.randn(200, 1)
    >>> backbone = kleros.layers.SpectralLinear(in_features=3, out_features=16, coeff=0.95)
    >>> head = kleros.layers.SparseGPRegressionNormal(
    ...     in_features=16, event_shape=1, num_inducing=20
    ... )
    >>> head = head.estimate_target_stats_(y)
    >>> with torch.no_grad():
    ...     head = head.init_inducing_(backbone(x))
    >>> model = nn.Sequential(backbone, head)
    >>> loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y))
    >>> params = model(x[:8])
    >>> sorted(params)
    ['epistemic_scale', 'loc', 'noise_scale', 'ood_rank', 'ood_score']
    >>> loss_fn(params, y[:8]).shape
    torch.Size([])
    >>> head.ood_score(params).shape
    torch.Size([8])
    """

    def __init__(
        self,
        *,
        in_features: int,
        event_shape: int | Sequence[int] = (),
        num_inducing: int = 50,
        kernel: str = "rbf",
        target_loc: float | Tensor | None = None,
        target_scale: float | Tensor | None = None,
        min_positive: float = 1e-6,
    ) -> None:
        num_inducing = check_num_inducing(type(self).__name__, num_inducing)
        kernel = check_kernel(type(self).__name__, kernel)
        super().__init__(
            in_features=in_features,
            event_shape=event_shape,
            target_loc=target_loc,
            target_scale=target_scale,
            min_positive=min_positive,
        )
        E = math.prod(self.event_shape)
        self._init_gp(E, num_inducing, kernel)
        start = float(_math.inverse_softplus(torch.tensor(1.0 - min_positive, dtype=torch.float64)))
        self.noise_rho = nn.Parameter(torch.full((E,), start))

    def _signature_kwargs(self) -> dict[str, object]:
        kwargs = super()._signature_kwargs()
        if self.num_inducing != 50:
            kwargs["num_inducing"] = self.num_inducing
        if self.kernel != "rbf":
            kwargs["kernel"] = self.kernel
        return kwargs

    def _constructor_kwargs(self) -> dict[str, object]:
        return {
            **super()._constructor_kwargs(),
            "num_inducing": self.num_inducing,
            "kernel": self.kernel,
        }

    def param_specs(self) -> dict[str, ParamSpec]:
        """Declare ``loc``, ``noise_scale``, ``epistemic_scale``, ``ood_score``, ``ood_rank``.

        ``loc`` (role ``"location"``), ``noise_scale`` and ``epistemic_scale`` (role
        ``"scale"``) have shape ``event_shape``; ``ood_score`` and ``ood_rank`` (NaN until
        :meth:`estimate_ood_reference_` has run) have shape ``()`` and no role: the outputs
        share them. The head computes them from the features, so there is no raw layout.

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
        >>> list(kleros.layers.SparseGPRegressionNormal(in_features=4).param_specs())
        ['loc', 'noise_scale', 'epistemic_scale', 'ood_score', 'ood_rank']
        """
        return {
            **super().param_specs(),
            "ood_score": ParamSpec((), "real"),
            "ood_rank": ParamSpec((), "real"),
        }

    def init_inducing_(
        self, features: Tensor, generator: torch.Generator | None = None
    ) -> "SparseGPRegressionNormal":
        """Set the inducing points to training features, and the lengthscale to their spread.

        Draws ``num_inducing`` rows of ``features`` without replacement as the inducing
        points, and sets the lengthscale to the mean distance between at most 1000 rows.
        The variational posterior restarts at the prior. Call it once before training,
        under :func:`torch.no_grad`, with the features of a few thousand training inputs;
        calling it again after a few epochs moves the points to features that already
        have structure.

        Parameters
        ----------
        features : Tensor of shape (N, in_features)
            Features of training inputs, ``backbone(x_train)``. ``N >= num_inducing``.
        generator : torch.Generator, default=None
            Random generator of the draw. ``None`` means the global one.

        Returns
        -------
        SparseGPRegressionNormal
            The head itself.

        Raises
        ------
        ValueError
            If ``features`` does not have ``in_features`` columns, has fewer rows than
            ``num_inducing`` or than 2, is not finite, or has all rows equal.

        See Also
        --------
        estimate_target_stats_ : The other step before training.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPRegressionNormal(in_features=4, num_inducing=10)
        >>> head = head.init_inducing_(torch.randn(100, 4))
        >>> bool(head.inducing_initialised)
        True
        """
        self._init_inducing(features, generator)
        return self

    def fit_posterior_(
        self,
        batches: Iterable[tuple[Tensor, ...]],
        *,
        num_train: int | None = None,
        kl_weight: float = 1.0,
        fit_noise: bool = False,
    ) -> "SparseGPRegressionNormal":
        r"""Set ``q(u)`` and the constant to the optimum of the bound, in place.

        Read more in the :ref:`User Guide <sparse-gp-fit>`.

        For fixed features, hyper-parameters, inducing points and noise levels, the
        bound that :class:`~kleros.losses.ELBOLoss` maximises is maximised by a Gaussian
        ``q(u)`` in closed form [1]_, with the prior scaled by ``kl_weight``: one
        natural-gradient step of size 1 [2]_. This method accumulates the sufficient
        statistics of ``batches`` in float64 on the CPU, solves for it and writes it into
        ``inducing_loc``, ``scale_tril_raw`` and ``constant``. With ``fit_noise=True`` it
        also sets ``noise_rho``, alternating with ``q(u)`` until both stop moving (EM). It
        adds no parameter, changes nothing else (the inducing points, the lengthscale and
        the output scale stay) and keeps nothing between calls.

        Call it after training, with the layers below in ``eval`` mode, on the training
        features; skipping it is safe. With fixed hyper-parameters and features, call it
        in place of training ``q(u)``. Call it again whenever the layers below, the
        inducing points or the hyper-parameters change.

        Parameters
        ----------
        batches : iterable of tuple of Tensor
            Pairs ``(features, y)`` or triples ``(features, y, mask)``, as
            :meth:`VariationalRegressionNormal.fit_posterior_` takes them.
        num_train : int, default=None
            ``num_train`` of the :class:`~kleros.losses.ELBOLoss` whose bound is
            maximised. ``None`` means the number of rows of ``batches``.
        kl_weight : float, default=1.0
            ``kl_weight`` of that loss, ``> 0``.
        fit_noise : bool, default=False
            Also set the noise level; see
            :meth:`VariationalRegressionNormal.fit_posterior_`.

        Returns
        -------
        SparseGPRegressionNormal
            The head itself.

        Raises
        ------
        ValueError
            If a batch is not a pair or a triple of tensors of matching shapes, an observed
            target is not finite, ``batches`` has no row, an output has no observed
            target, ``num_train``, ``kl_weight`` or ``fit_noise`` is invalid, or the
            posterior is narrower than the head can store.
        TypeError
            If ``mask`` is not a bool tensor.

        See Also
        --------
        init_inducing_ : Places the inducing points before training.
        VariationalRegressionNormal.fit_posterior_ : The same for the linear last layer.

        Notes
        -----
        With :math:`a = L^{-1} k(Z, \phi)` (the whitened basis of the head, ``L``
        the Cholesky factor of :math:`K_{ZZ}`) and, for output :math:`j` with ``J``
        outputs, :math:`G_j = \sum a a^\top` over its observed rows, the optimum is

        .. math::

            S^{-1} = I + \frac{1}{\beta J} \sum_j \frac{G_j}{\sigma_j^2},

        shared by the outputs, with the means and the constants (which have no prior)
        from the normal equations of the regression of :math:`\tilde y_j` on
        :math:`(a, 1)` with the prior precision :math:`\beta` on :math:`a`. The factor
        of :math:`S` comes from the Cholesky factor of :math:`S^{-1}`, never from an
        inverse. The cost is :math:`O(N M^2)` for the statistics and :math:`O(J M^3)` for
        the solve. Targets are standardised with the head's statistics; per-row
        statistics and per-sample weights are not supported.

        References
        ----------
        .. [1] J. Hensman, N. Fusi and N. D. Lawrence, "Gaussian processes for big data",
           UAI 2013. :arxiv:`1309.6835`
        .. [2] H. Salimbeni, S. Eleftheriadis and J. Hensman, "Natural gradients in
           practice: non-conjugate variational inference in Gaussian process models",
           AISTATS 2018. :arxiv:`1803.09151`

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> _ = torch.manual_seed(0)
        >>> x = torch.rand(400, 1) * 4 - 2
        >>> y = torch.sin(2 * x[:, 0]) + 0.1 * torch.randn(400)
        >>> head = kleros.layers.SparseGPRegressionNormal(in_features=1, num_inducing=20)
        >>> head = head.init_inducing_(x).fit_posterior_([(x, y)], fit_noise=True)
        >>> round(float(head.noise_stddev(head(x)).detach()[0]), 1)
        0.1
        """
        check_fit_args(type(self).__name__, num_train, kl_weight, fit_noise)
        fit_sparse_gp(self, batches, num_train, float(kl_weight), fit_noise)
        return self

    def _unit_params(self, raw: Tensor) -> Params:
        mean, var, s0 = self._gp(raw)
        shape = raw.shape[:-1] + self.event_shape
        epi = torch.sqrt(var + torch.finfo(raw.dtype).tiny)[..., None].expand(mean.shape)
        noise = self._noise().to(raw.dtype).expand(mean.shape)
        score = torch.clamp(var / s0, 0, 1)
        if self.ood_reference is not None:
            rank = self._ood_rank(score)
        else:
            rank = torch.full_like(score, math.nan)
        return {
            "loc": mean.reshape(shape),
            "noise_scale": noise.reshape(shape),
            "epistemic_scale": epi.reshape(shape),
            "ood_score": score,
            "ood_rank": rank,
        }

    def _ood_raw(self, raw: Tensor) -> Tensor:
        _, var, s0 = self._gp(raw)
        return torch.clamp(var / s0, 0, 1)

    def _posterior_kl(self) -> Tensor:
        return self._gp_kl()

    def supported_summaries(self) -> tuple[str, ...]:
        """Return ``("mean", "stddev", "noise_stddev", "epistemic_stddev", "ood_score")``.

        Each is a head method of that name that takes ``p``; the exporters accept them in
        ``summaries=``. ``"ood_rank"`` joins them once :meth:`estimate_ood_reference_` has
        run.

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
        >>> kleros.layers.SparseGPRegressionNormal(in_features=4).supported_summaries()
        ('mean', 'stddev', 'noise_stddev', 'epistemic_stddev', 'entropy', 'ood_score')
        """
        rank = ("ood_rank",) if self.ood_reference is not None else ()
        scales = ("mean", "stddev", "noise_stddev", "epistemic_stddev")
        return scales + self._entropy_summary() + ("ood_score",) + rank

    @_no_autocast
    def ood_score(self, p: Params) -> Tensor:
        r"""Return the out-of-distribution score :math:`\min(1, \sigma_f^2 / \sigma_0^2)`.

        The share of the prior variance of the regression function that the training
        data has not explained: 0 on well-covered training features, 1 far from them. It
        has no units. Its values depend on the learned lengthscale, so compare it within
        one model; inputs between clusters of data often score only a few percent, yet
        far above the training inputs.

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
        epistemic_stddev : The same uncertainty in the units of the target.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPRegressionNormal(in_features=4, num_inducing=10)
        >>> head.ood_score(head(torch.zeros(3, 4))).detach()  # before training: the prior
        tensor([1., 1., 1.])
        """
        self._check_summary("ood_score")
        p, _ = self._check_params(p)
        return p["ood_score"]

    def estimate_ood_reference_(
        self, batches: Tensor | Iterable[Tensor]
    ) -> "SparseGPRegressionNormal":
        """Store the quantiles of ``ood_score`` on validation features, for :meth:`ood_rank`.

        Read more in the :ref:`User Guide <sparse-gp-rank>`.

        Computes ``ood_score`` of every row of ``batches`` and stores 1001 quantiles of it,
        at the levels ``0, 0.001, ..., 1``, as the buffer ``ood_reference``. Nothing else is
        kept between calls. Call it after training, under :func:`torch.no_grad`, on
        held-out validation features: training features score lower than new inputs from
        the same distribution, and would make every new input look unfamiliar. Call it
        again whenever the model changes.

        Parameters
        ----------
        batches : Tensor or iterable of Tensor
            Features of shape ``(*batch_shape, in_features)``, for example
            ``backbone(x_val)`` or a generator over a data loader.

        Returns
        -------
        SparseGPRegressionNormal
            The head itself.

        Raises
        ------
        ValueError
            If a batch does not have ``in_features`` columns, there are no rows, or a score
            is not finite.

        See Also
        --------
        ood_rank : Serves the rank against this reference.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPRegressionNormal(in_features=2, num_inducing=10)
        >>> head = head.init_inducing_(torch.randn(100, 2))
        >>> head.estimate_ood_reference_(torch.randn(500, 2)).ood_reference.shape
        torch.Size([1001])
        """
        self._fit_ood_reference(batches)
        return self

    @_no_autocast
    def ood_rank(self, p: Params) -> Tensor:
        r"""Return the share of validation inputs that are more familiar than this one.

        Read more in the :ref:`User Guide <sparse-gp-rank>`.

        The mid-rank of ``ood_score`` among the quantiles :math:`q_i` stored by
        :meth:`estimate_ood_reference_`,
        :math:`\tfrac12 (\mathrm{mean}_i [s > q_i] + \mathrm{mean}_i [s \ge q_i])`, in
        ``[0, 1]``: about 0.5 for a typical validation input, 1 for an input more
        unfamiliar than all of them. Unlike ``ood_score`` its thresholds mean the same for
        every model: 0.99 flags the inputs more unfamiliar than 99 % of validation inputs.
        Ties count half, so inputs that share the score of many validation inputs (0 or 1
        at the clamp) get the middle of their range.

        Parameters
        ----------
        p : dict of str to Tensor
            Distribution parameters returned by the head.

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
        ood_score : The raw score that is ranked.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> head = kleros.layers.SparseGPRegressionNormal(in_features=2, num_inducing=10)
        >>> head = head.init_inducing_(torch.randn(100, 2))
        >>> head = head.estimate_ood_reference_(torch.randn(500, 2))
        >>> head.ood_rank(head(torch.full((1, 2), 50.0))).detach()  # far: above all
        tensor([1.])
        """
        self._check_summary("ood_rank")
        p, _ = self._check_params(p)
        return p["ood_rank"]

    def _summary_hint(self, name: str) -> str:
        return self._rank_hint(name)

    def _loss_warnings(self, p: Params, y: Tensor, observed: Tensor) -> list[str]:
        return [] if bool(self.inducing_initialised) else [self._not_initialised_message()]

    def _export_warnings(self, p: Params, summaries: Sequence[str]) -> list[str]:
        return self._gp_export_warnings()
