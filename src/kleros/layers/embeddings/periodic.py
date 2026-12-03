"""Periodic embeddings of numerical features (PLR).

Ported from ``rtdl_num_embeddings`` 0.0.12 (Copyright 2023 Yandex LLC, Apache
License 2.0; see ``LICENSE.rtdl-num-embeddings`` in this folder).
Changes: keyword-only arguments (``num_features``, ``embedding_dim``,
``num_frequencies``), the ``output_shape`` attribute in place of ``get_output_shape()``,
phases and their cosine and sine computed in at least float32 with autocast off, any
batch shape, errors that name the fix.
"""

import math

import torch
from torch import Tensor, nn

from kleros.layers.embeddings._base import (
    PerFeatureLinear,
    autocast_off,
    check_bool,
    check_input,
    check_int,
    check_positive,
    compute_dtype,
)

__all__ = ["PeriodicEmbeddings"]


class _Periodic(nn.Module):
    """Frequencies ``c``, ``[num_features, k]``, and ``[cos(2πcx), sin(2πcx)]``."""

    def __init__(self, num_features: int, num_frequencies: int, sigma: float) -> None:
        super().__init__()
        self.sigma = sigma
        self.weight = nn.Parameter(torch.empty(num_features, num_frequencies))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Draw the frequencies from ``N(0, sigma²)`` truncated at ``±3 sigma``."""
        bound = 3 * self.sigma
        nn.init.trunc_normal_(self.weight, 0.0, self.sigma, a=-bound, b=bound)

    def forward(self, x: Tensor) -> Tensor:
        """Return ``[cos(2πcx), sin(2πcx)]``, ``[B..., F, 2k]``, in at least float32."""
        dtype = compute_dtype(x.dtype, self.weight.dtype)
        with autocast_off(x.device.type):
            phase = 2 * math.pi * self.weight.to(dtype) * x.to(dtype)[..., None]
            return torch.cat([torch.cos(phase), torch.sin(phase)], -1)


class PeriodicEmbeddings(nn.Module):
    r"""Periodic embedding of each numerical feature (PLR).

    Maps every scalar feature to the cosines and sines of ``num_frequencies`` learned
    frequencies, then to ``embedding_dim`` values with a linear layer and a ReLU. Like
    Fourier features, the periodic functions let an MLP fit targets that change quickly
    or irregularly with a feature, which plain inputs make hard to learn.

    Read more in the :ref:`User Guide <numerical-embeddings>`.

    Parameters
    ----------
    num_features : int
        Number of numerical features, the last dim of the input.
    embedding_dim : int, default=24
        Size of the vector of each feature. The default suits an MLP backbone;
        attention-based backbones usually need more.
    num_frequencies : int, default=48
        Number of frequencies :math:`k` of each feature.
    frequency_init_scale : float, default=0.01
        Standard deviation :math:`\sigma > 0` of the initial frequencies. The most
        important hyperparameter: values too large hurt more than values too small. Tune
        it on a log scale in about ``[0.01, 1]``.
    activation : bool, default=True
        Whether a ReLU follows the linear layer. ``False`` gives the "PL" variant.
    lite : bool
        Whether the linear layer is shared by all features (the lighter variant of
        TabR [2]_) instead of one per feature.

    Attributes
    ----------
    periodic : Module
        Holds the frequencies, ``periodic.weight`` of shape
        ``(num_features, num_frequencies)``.
    linear : Module
        The linear layer from ``2 * num_frequencies`` to ``embedding_dim`` values:
        :class:`torch.nn.Linear` with ``lite=True``, one per feature otherwise
        (``linear.weight`` of shape ``(num_features, 2 * num_frequencies,
        embedding_dim)``).
    activation : bool
        Whether a ReLU follows the linear layer.
    output_shape : torch.Size
        ``(num_features, embedding_dim)``, the output shape without the batch dims.

    Raises
    ------
    ValueError
        If a size is not a positive int, ``frequency_init_scale`` is not positive and
        finite, or ``lite=True`` with ``activation=False``.

    See Also
    --------
    PiecewiseLinearEmbeddings : Embeddings of quantile bins, easier to interpret.
    LinearReLUEmbeddings : Lighter, usually less accurate.

    Notes
    -----
    The embedding of feature :math:`i` is

    .. math::

        v_i = \left[\cos(2\pi c_i x_i), \sin(2\pi c_i x_i)\right] \in \mathbb{R}^{2k},
        \qquad e_i(x_i) = \mathrm{ReLU}(W_i v_i + b_i) \in \mathbb{R}^d,

    with frequencies :math:`c_i \in \mathbb{R}^k` drawn from
    :math:`\mathcal N(0, \sigma^2)` truncated at :math:`\pm 3\sigma`, and
    :math:`W_i, b_i` uniform in :math:`(-1/\sqrt{2k}, 1/\sqrt{2k})` [1]_ (one
    :class:`torch.nn.Linear` for every :math:`i` with ``lite=True``). The frequencies
    are trained. Small initial frequencies make :math:`v_i` nearly linear in
    :math:`x_i` at the start; training raises them where the target needs it.

    The phase :math:`2\pi c_i x_i`, its cosine and its sine are computed in at least
    float32 with autocast off: bfloat16 rounds a phase near 100 to a multiple of 0.5,
    which moves its cosine by up to 0.25 (0.97 instead of 1.0 at 100.3). Inputs should
    still be standardised, because the phase grows with :math:`|x_i|`. The result is
    cast to the dtype of the linear layer. Exported graphs use ``Cos`` and ``Sin``.

    References
    ----------
    .. [1] Y. Gorishniy, I. Rubachev and A. Babenko, "On embeddings for numerical
       features in tabular deep learning", NeurIPS 2022. :arxiv:`2203.05556`
    .. [2] Y. Gorishniy, I. Rubachev, N. Kartashev, D. Shlenskii, A. Kotelnikov and
       A. Babenko, "TabR: Tabular deep learning meets nearest neighbors", ICLR 2024.
       :arxiv:`2307.14338`
    .. [3] M. Tancik et al., "Fourier features let networks learn high frequency
       functions in low dimensional domains", NeurIPS 2020. :arxiv:`2006.10739`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> embeddings = kleros.layers.PeriodicEmbeddings(num_features=3, lite=True)
    >>> embeddings.output_shape
    torch.Size([3, 24])
    >>> embeddings(torch.randn(8, 3)).shape
    torch.Size([8, 3, 24])
    >>> embeddings.periodic.weight.shape  # the frequencies
    torch.Size([3, 48])
    """

    def __init__(
        self,
        *,
        num_features: int,
        embedding_dim: int = 24,
        num_frequencies: int = 48,
        frequency_init_scale: float = 0.01,
        activation: bool = True,
        lite: bool,
    ) -> None:
        super().__init__()
        name = "PeriodicEmbeddings"
        self.num_features = check_int(name, "num_features", num_features)
        self.embedding_dim = check_int(name, "embedding_dim", embedding_dim)
        self.num_frequencies = check_int(name, "num_frequencies", num_frequencies)
        self.frequency_init_scale = check_positive(
            name, "frequency_init_scale", frequency_init_scale
        )
        self.lite = check_bool(name, "lite", lite)
        check_bool(name, "activation", activation)
        if lite and not activation:
            raise ValueError(
                "PeriodicEmbeddings(lite=True) shares its linear layer between features and "
                "needs activation=True; pass activation=True, or lite=False for the "
                "variant without ReLU"
            )
        self.output_shape = torch.Size((num_features, embedding_dim))
        self.periodic = _Periodic(num_features, num_frequencies, self.frequency_init_scale)
        self.linear: nn.Linear | PerFeatureLinear = (
            nn.Linear(2 * num_frequencies, embedding_dim)
            if lite
            else PerFeatureLinear(num_features, 2 * num_frequencies, embedding_dim)
        )
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        """Embed each feature.

        Computes the cosines and sines of the frequencies of each feature in at least
        float32, then applies the linear layer and, with ``activation=True``, a ReLU.

        Parameters
        ----------
        x : Tensor of shape (*batch_shape, num_features)
            Numerical features, standardised.

        Returns
        -------
        Tensor of shape (*batch_shape, num_features, embedding_dim)
            The embeddings, in the dtype of the linear layer.

        Raises
        ------
        ValueError
            If the last dim of ``x`` is not ``num_features``.

        See Also
        --------
        PiecewiseLinearEmbeddings.forward : Embeddings of quantile bins instead.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> embeddings = kleros.layers.PeriodicEmbeddings(
        ...     num_features=2, embedding_dim=8, activation=False, lite=False
        ... )
        >>> embeddings(torch.zeros(4, 5, 2)).shape
        torch.Size([4, 5, 2, 8])
        """
        x = check_input(
            f"PeriodicEmbeddings(num_features={self.num_features})", x, self.num_features
        )
        out = self.linear(self.periodic(x).to(self.linear.weight.dtype))
        return torch.relu(out) if self.activation else out

    def extra_repr(self) -> str:
        """Return the sizes and options shown by ``repr``."""
        return (
            f"num_features={self.num_features}, embedding_dim={self.embedding_dim}, "
            f"num_frequencies={self.num_frequencies}, "
            f"frequency_init_scale={self.frequency_init_scale:g}, "
            f"activation={self.activation}, lite={self.lite}"
        )
