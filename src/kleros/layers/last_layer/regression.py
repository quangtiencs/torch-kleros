"""Variational Bayesian last layers for regression (design 0002)."""

import math
from collections.abc import Sequence
from statistics import NormalDist

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kleros import _math
from kleros._typing import Noise, Params
from kleros.layers.heads._base import ParamSpec, _no_autocast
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

__all__ = ["VariationalRegressionNormal", "VariationalRegressionStudentT"]


class _RegressionHead(_LastLayerHead):
    """Shared weights, posterior and bound of the regression last-layer heads.

    ``y_j = w_j^T phi~ + eps_j`` in standardised units, with ``q(w_j)`` Gaussian and the
    noise ``eps_j ~ N(0, sigma_j^2)``. Subclasses provide the predictive family.
    """

    has_rsample = True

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

    # ------------------------------------------------------------------ posterior

    def _prior_scales(self, dtype: torch.dtype, device: torch.device) -> Tensor:
        s = torch.full((self.in_features + int(self._layer_bias),), self._layer_prior_scale)
        if self._layer_bias:
            s[-1] = self._layer_bias_prior_scale
        return s.to(dtype=dtype, device=device)

    def _noise(self) -> Tensor:
        """Return the noise standard deviation in standardised units, ``[E]``."""
        return F.softplus(self.noise_rho) + self.min_positive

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


class VariationalRegressionNormal(_RegressionHead):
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
        means ``1/sqrt(in_features)``, which assumes features of order 1 each.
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
        ('mean', 'stddev', 'noise_stddev', 'epistemic_stddev')
        """
        return ("mean", "stddev", "noise_stddev", "epistemic_stddev")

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


class VariationalRegressionStudentT(_RegressionHead):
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
        means ``1/sqrt(in_features)``, which assumes features of order 1 each.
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
    ``kl_weight`` match.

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
            ``"noise_stddev"`` and ``"epistemic_stddev"``.

        See Also
        --------
        default_summaries : The summaries served by default.

        Examples
        --------
        >>> import kleros
        >>> kleros.layers.VariationalRegressionStudentT(
        ...     in_features=4, num_train=10
        ... ).supported_summaries()
        ('mean', 'stddev', 'noise_stddev', 'epistemic_stddev')
        """
        moments = tuple(n for n, ok in (("mean", self.df > 1), ("stddev", self.df > 2)) if ok)
        return moments + ("noise_stddev", "epistemic_stddev")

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
