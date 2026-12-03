"""Linear and linear-ReLU embeddings of numerical features.

Ported from ``rtdl_num_embeddings`` 0.0.12 (Copyright 2023 Yandex LLC, Apache
License 2.0; see ``LICENSE.rtdl-num-embeddings`` in this folder).
Changes: keyword-only arguments (``num_features``, ``embedding_dim``), the
``output_shape`` attribute in place of ``get_output_shape()``, inputs cast to the dtype
of the weights, errors that name the fix.
"""

import torch
from torch import Tensor, nn

from kleros.layers.embeddings._base import check_input, check_int

__all__ = ["LinearEmbeddings", "LinearReLUEmbeddings"]


class LinearEmbeddings(nn.Module):
    r"""Linear embedding of each numerical feature.

    Maps every scalar feature :math:`x_i` to its own vector :math:`w_i x_i + b_i`, so
    that a backbone receives ``num_features`` vectors instead of ``num_features``
    scalars. It is the baseline of the numerical embeddings; the non-linear ones
    usually train better models.

    Read more in the :ref:`User Guide <numerical-embeddings>`.

    Parameters
    ----------
    num_features : int
        Number of numerical features, the last dim of the input.
    embedding_dim : int
        Size of the vector of each feature.

    Attributes
    ----------
    weight, bias : Parameter of shape (num_features, embedding_dim)
        :math:`w_i` and :math:`b_i` of each feature.
    output_shape : torch.Size
        ``(num_features, embedding_dim)``, the output shape without the batch dims.

    Raises
    ------
    ValueError
        If ``num_features`` or ``embedding_dim`` is not a positive int.

    See Also
    --------
    LinearReLUEmbeddings : The same map followed by a ReLU.
    PeriodicEmbeddings : Periodic features; better on most tabular tasks.
    PiecewiseLinearEmbeddings : Embeddings of quantile bins; better on most tasks.

    Notes
    -----
    The embedding of feature :math:`i` is

    .. math::

        e_i(x_i) = w_i \, x_i + b_i \in \mathbb{R}^d,

    with :math:`d` = ``embedding_dim``. The weights start uniform in
    :math:`(-1/\sqrt d, 1/\sqrt d)`. Followed by a linear layer, the embedding folds
    into it after training: a linear embedding changes training, not the function
    class [1]_. The input is cast to the dtype of the weights.

    References
    ----------
    .. [1] Y. Gorishniy, I. Rubachev and A. Babenko, "On embeddings for numerical
       features in tabular deep learning", NeurIPS 2022. :arxiv:`2203.05556`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> embeddings = kleros.layers.LinearEmbeddings(num_features=3, embedding_dim=4)
    >>> embeddings.output_shape
    torch.Size([3, 4])
    >>> embeddings(torch.randn(8, 3)).shape
    torch.Size([8, 3, 4])
    """

    def __init__(self, *, num_features: int, embedding_dim: int) -> None:
        super().__init__()
        name = "LinearEmbeddings"
        self.num_features = check_int(name, "num_features", num_features)
        self.embedding_dim = check_int(name, "embedding_dim", embedding_dim)
        self.output_shape = torch.Size((num_features, embedding_dim))
        self.weight = nn.Parameter(torch.empty(num_features, embedding_dim))
        self.bias = nn.Parameter(torch.empty(num_features, embedding_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Draw the weights uniform in ``±1/sqrt(embedding_dim)``.

        The constructor calls it.

        See Also
        --------
        torch.nn.init.uniform_ : The initialiser it uses.

        Examples
        --------
        >>> import kleros
        >>> embeddings = kleros.layers.LinearEmbeddings(num_features=2, embedding_dim=4)
        >>> embeddings.reset_parameters()
        >>> bool(embeddings.weight.abs().max() <= 0.5)
        True
        """
        bound = self.embedding_dim**-0.5
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """Embed each feature.

        Every feature gets its own weight and bias; the features are not mixed.

        Parameters
        ----------
        x : Tensor of shape (*batch_shape, num_features)
            Numerical features, standardised or not.

        Returns
        -------
        Tensor of shape (*batch_shape, num_features, embedding_dim)
            ``weight * x[..., None] + bias``, in the dtype of the weights.

        Raises
        ------
        ValueError
            If the last dim of ``x`` is not ``num_features``.

        See Also
        --------
        LinearReLUEmbeddings.forward : The same map followed by a ReLU.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> embeddings = kleros.layers.LinearEmbeddings(num_features=3, embedding_dim=2)
        >>> embeddings(torch.zeros(5, 4, 3)).shape
        torch.Size([5, 4, 3, 2])
        """
        x = check_input(f"LinearEmbeddings(num_features={self.num_features})", x, self.num_features)
        return torch.addcmul(self.bias, self.weight, x.to(self.weight.dtype)[..., None])

    def extra_repr(self) -> str:
        """Return the sizes shown by ``repr``."""
        return f"num_features={self.num_features}, embedding_dim={self.embedding_dim}"


class LinearReLUEmbeddings(nn.Module):
    r"""Linear embedding of each numerical feature, followed by a ReLU.

    The simplest non-linear embedding: every scalar feature :math:`x_i` becomes
    :math:`\mathrm{ReLU}(w_i x_i + b_i)`. Light and easy to use, it already improves
    most MLPs on tabular data, though less than the periodic and piecewise-linear
    embeddings.

    Read more in the :ref:`User Guide <numerical-embeddings>`.

    Parameters
    ----------
    num_features : int
        Number of numerical features, the last dim of the input.
    embedding_dim : int, default=32
        Size of the vector of each feature. The default suits an MLP backbone;
        attention-based backbones usually need more.

    Attributes
    ----------
    linear : LinearEmbeddings
        The linear embedding before the ReLU.
    output_shape : torch.Size
        ``(num_features, embedding_dim)``, the output shape without the batch dims.

    Raises
    ------
    ValueError
        If ``num_features`` or ``embedding_dim`` is not a positive int.

    See Also
    --------
    LinearEmbeddings : Without the ReLU.
    PeriodicEmbeddings : Periodic features; better on most tabular tasks.

    Notes
    -----
    The embedding of feature :math:`i` is

    .. math::

        e_i(x_i) = \max(0, w_i \, x_i + b_i) \in \mathbb{R}^d,

    with :math:`d` = ``embedding_dim``, initialised as :class:`LinearEmbeddings` [1]_.

    References
    ----------
    .. [1] Y. Gorishniy, I. Rubachev and A. Babenko, "On embeddings for numerical
       features in tabular deep learning", NeurIPS 2022. :arxiv:`2203.05556`

    Examples
    --------
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> embeddings = kleros.layers.LinearReLUEmbeddings(num_features=3)
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> model = nn.Sequential(
    ...     embeddings,
    ...     nn.Flatten(),
    ...     nn.Linear(embeddings.output_shape.numel(), head.input_size),
    ...     head,
    ... )
    >>> model(torch.randn(8, 3))["loc"].shape
    torch.Size([8, 1])
    """

    def __init__(self, *, num_features: int, embedding_dim: int = 32) -> None:
        super().__init__()
        name = "LinearReLUEmbeddings"
        check_int(name, "num_features", num_features)
        check_int(name, "embedding_dim", embedding_dim)
        self.num_features = num_features
        self.embedding_dim = embedding_dim
        self.output_shape = torch.Size((num_features, embedding_dim))
        self.linear = LinearEmbeddings(num_features=num_features, embedding_dim=embedding_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Embed each feature.

        Applies the linear embedding of each feature, then a ReLU.

        Parameters
        ----------
        x : Tensor of shape (*batch_shape, num_features)
            Numerical features, standardised or not.

        Returns
        -------
        Tensor of shape (*batch_shape, num_features, embedding_dim)
            ``relu(weight * x[..., None] + bias)``, in the dtype of the weights.

        Raises
        ------
        ValueError
            If the last dim of ``x`` is not ``num_features``.

        See Also
        --------
        LinearEmbeddings.forward : Without the ReLU.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> embeddings = kleros.layers.LinearReLUEmbeddings(
        ...     num_features=3, embedding_dim=4
        ... )
        >>> bool((embeddings(torch.randn(8, 3)) >= 0).all())
        True
        """
        x = check_input(
            f"LinearReLUEmbeddings(num_features={self.num_features})", x, self.num_features
        )
        return torch.relu(self.linear(x))

    def extra_repr(self) -> str:
        """Return the sizes shown by ``repr``."""
        return f"num_features={self.num_features}, embedding_dim={self.embedding_dim}"
