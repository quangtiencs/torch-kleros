"""Bayesian linear layer with the local reparameterisation trick."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kleros.layers.bayesian._base import (
    BayesianModule,
    check_scales,
    gaussian_kl,
    rho_for,
    sample_preactivation,
    scale_of,
)

__all__ = ["BayesianLinear"]


class BayesianLinear(BayesianModule):
    r"""Linear layer with a mean-field Gaussian posterior over its weights.

    The Bayesian counterpart of :class:`torch.nn.Linear`: each weight and bias has a
    learned mean and standard deviation. In training, the layer samples its output with the
    local reparameterisation trick, which draws the pre-activations instead of the weights:
    the cost is about two matrix products, and the gradient noise is lower than with
    sampled weights. In ``eval`` mode it applies the posterior mean, so a trained model
    exports like one with :class:`torch.nn.Linear`. Use it to learn epistemic uncertainty,
    the uncertainty about the weights that shrinks with more data; the head models the
    aleatoric noise.

    Read more in the :ref:`User Guide <bayesian>`.

    Parameters
    ----------
    in_features, out_features : int
        Sizes of each input and output sample, as in :class:`torch.nn.Linear`.
    bias : bool, default=True
        Whether the layer has a Bayesian bias.
    prior_scale : float, default=None
        Standard deviation :math:`\sigma_p` of the zero-mean Gaussian prior of every weight
        and bias. ``None`` means ``1 / sqrt(in_features)``, the scale of a standard
        initialisation, so that the prior favours pre-activations of order one.
    init_scale : float, default=0.1
        Initial posterior standard deviation, as a fraction of ``prior_scale``. Small
        values start close to a deterministic network, which keeps early training stable.

    Attributes
    ----------
    weight_loc, weight_rho : Parameter of shape (out_features, in_features)
        Posterior mean of the weights and its unconstrained scale.
    bias_loc, bias_rho : Parameter of shape (out_features,) or None
        The same for the bias, ``None`` without one.
    prior_scale : float
        The prior standard deviation in use.

    Raises
    ------
    ValueError
        If a size is not a positive int, ``prior_scale`` is not positive and finite, or
        ``init_scale`` is not in ``(0, 1]``.

    See Also
    --------
    kleros.layers.BayesianConv2d : The convolutional counterpart.
    kleros.losses.ELBOLoss : The loss that adds :meth:`kl` to the negative log likelihood.

    Notes
    -----
    The posterior is :math:`w_{ij} \sim \mathcal{N}(\mu_{ij}, \sigma_{ij}^2)` with
    :math:`\sigma = \operatorname{softplus}(\rho) + 10^{-6} \sigma_p`. For an input
    :math:`x`, the pre-activation of output :math:`j` is Gaussian with mean
    :math:`\sum_i \mu_{ij} x_i + \mu_{b,j}` and variance
    :math:`\sum_i \sigma_{ij}^2 x_i^2 + \sigma_{b,j}^2` [1]_; training draws it directly,
    independently for every sample in the batch. The variance is computed in at least
    float32, also under :class:`torch.autocast`. The divergence to the prior is closed
    form and centred,

    .. math::

        \mathrm{KL}(q \,\|\, p) = \frac12 \sum \left(
            \phi\!\left(\frac{\sigma^2}{\sigma_p^2}\right) + \frac{\mu^2}{\sigma_p^2}
        \right), \qquad \phi(r) = r - 1 - \log r \ge 0,

    so it stays exact when the posterior is close to the prior. Weights and biases start
    as in :class:`torch.nn.Linear`, with :math:`\sigma = \text{init\_scale} \cdot \sigma_p`.

    References
    ----------
    .. [1] D. P. Kingma, T. Salimans and M. Welling, "Variational dropout and the local
       reparameterization trick", NeurIPS 2015. :arxiv:`1506.02557`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> torch.manual_seed(0)  # doctest: +ELLIPSIS
    <torch._C.Generator object at ...>
    >>> layer = kleros.layers.BayesianLinear(in_features=3, out_features=2)
    >>> x = torch.randn(4, 3)
    >>> layer.eval()(x).shape  # the posterior mean: deterministic
    torch.Size([4, 2])
    >>> bool(layer(x).equal(layer(x)))
    True
    >>> layer.kl().shape
    torch.Size([])
    """

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        bias: bool = True,
        prior_scale: float | None = None,
        init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        for name, size in (("in_features", in_features), ("out_features", out_features)):
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError(f"BayesianLinear needs an int {name} >= 1, got {size!r}")
        self.in_features, self.out_features = in_features, out_features
        self.prior_scale = check_scales("BayesianLinear", prior_scale, init_scale, in_features)
        self.init_scale = float(init_scale)
        rho = rho_for(self.init_scale * self.prior_scale, self.prior_scale)
        self.weight_loc = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), rho))
        self.bias_loc: nn.Parameter | None = None
        self.bias_rho: nn.Parameter | None = None
        if bias:
            self.bias_loc = nn.Parameter(torch.empty(out_features))
            self.bias_rho = nn.Parameter(torch.full((out_features,), rho))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise the means as :class:`torch.nn.Linear` does, the scales to ``init_scale``.

        The weight means are Kaiming-uniform and the bias means uniform in
        ``(-1/sqrt(in_features), 1/sqrt(in_features))``; every posterior standard deviation
        becomes ``init_scale * prior_scale``. The constructor calls it.

        See Also
        --------
        torch.nn.Linear.reset_parameters : The initialisation of the means.

        Examples
        --------
        >>> import kleros
        >>> layer = kleros.layers.BayesianLinear(in_features=2, out_features=1)
        >>> layer.reset_parameters()
        """
        nn.init.kaiming_uniform_(self.weight_loc, a=math.sqrt(5))
        rho = rho_for(self.init_scale * self.prior_scale, self.prior_scale)
        with torch.no_grad():
            self.weight_rho.fill_(rho)
            if self.bias_loc is not None and self.bias_rho is not None:
                bound = 1 / math.sqrt(self.in_features)
                self.bias_loc.uniform_(-bound, bound)
                self.bias_rho.fill_(rho)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the layer: sampled pre-activations, or the posterior mean.

        When :attr:`sampling`, each pre-activation is drawn from its Gaussian, independently
        for every sample (local reparameterisation); otherwise the posterior mean is
        applied, as :class:`torch.nn.Linear` would.

        Parameters
        ----------
        x : Tensor of shape (*, in_features)
            Input.

        Returns
        -------
        Tensor of shape (*, out_features)
            A draw of the pre-activations when :attr:`sampling`, otherwise
            ``x @ weight_loc.T + bias_loc``.

        See Also
        --------
        kleros.infer.mc_predict : Several sampled passes, stacked.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> layer = kleros.layers.BayesianLinear(in_features=3, out_features=2)
        >>> layer(torch.randn(4, 3)).shape
        torch.Size([4, 2])
        """
        mean = F.linear(x, self.weight_loc, self.bias_loc)
        if not self.sampling:
            return mean
        # The variance in at least float32, also under autocast: x**2 overflows fp16.
        dtype = torch.promote_types(x.dtype, torch.float32)
        with torch.autocast(x.device.type, enabled=False):
            w_var = scale_of(self.weight_rho, self.prior_scale).to(dtype) ** 2
            b_var = None
            if self.bias_rho is not None:
                b_var = scale_of(self.bias_rho, self.prior_scale).to(dtype) ** 2
            xd = x.to(dtype)
            var = F.linear(xd * xd, w_var, b_var)
        return sample_preactivation(mean, var)

    def kl(self) -> Tensor:
        """Return the KL divergence from the posterior to the prior, a scalar tensor.

        The centred closed form of the class Notes, summed over the weights and the bias,
        recomputed on every call, never cached.

        Returns
        -------
        Tensor
            A scalar, at least float32.

        See Also
        --------
        kleros.infer.kl_divergence : The sum over a model.

        Examples
        --------
        >>> import kleros
        >>> layer = kleros.layers.BayesianLinear(in_features=3, out_features=2)
        >>> layer.kl().shape
        torch.Size([])
        """
        total = gaussian_kl(
            self.weight_loc, scale_of(self.weight_rho, self.prior_scale), self.prior_scale
        )
        if self.bias_loc is not None and self.bias_rho is not None:
            total = total + gaussian_kl(
                self.bias_loc, scale_of(self.bias_rho, self.prior_scale), self.prior_scale
            )
        return total

    def extra_repr(self) -> str:
        """Return the sizes and prior shown by ``repr``."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias_loc is not None}, prior_scale={self.prior_scale:.4g}"
        )
