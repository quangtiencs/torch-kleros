"""Random Fourier features of the RBF and Matérn kernels (designs 0012 and 0014)."""

import math
from typing import Any, Self

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kleros import _math
from kleros.layers.embeddings._base import autocast_off, compute_dtype
from kleros.layers.last_layer._gp import check_kernel

__all__ = ["RandomFourierFeatures"]

# Floor of the lengthscale, as for the sparse GP heads.
FLOOR = 1e-6
# Rows whose pairwise distances start the lengthscale, as ``init_inducing_``.
LENGTHSCALE_ROWS = 1000
# Smoothness nu of the Matérn kernels: their spectral density is a Student's t with
# 2 nu degrees of freedom (design 0014, D3).
NU = {"matern32": 1.5, "matern52": 2.5}


def _softplus_inverse(value: float) -> float:
    return float(_math.inverse_softplus(torch.tensor(value - FLOOR, dtype=torch.float64)))


class RandomFourierFeatures(nn.Module):
    r"""Random Fourier features of the RBF or a Matérn kernel.

    Maps its input to the cosines and sines of fixed random projections, so that the
    inner product of two outputs estimates the kernel of the two inputs. A
    linear layer on top is then an approximate kernel machine, and a Bayesian linear
    layer an approximate Gaussian process, at a cost linear in the number of rows.
    The projections are drawn once, orthogonal in blocks, and never trained; only the
    lengthscale is.

    Read more in the :ref:`User Guide <random-features>`.

    .. versionadded:: 0.9.0

    Parameters
    ----------
    in_features : int
        Size of each input sample, the last dim of the input.
    out_features : int
        Size of each output sample: an even number, a cosine and a sine for each of
        ``out_features // 2`` frequencies. The error of the kernel estimate falls as
        ``1 / sqrt(out_features)``.
    kernel : {"rbf", "matern32", "matern52"}, default="rbf"
        The kernel that the inner products estimate. ``"rbf"`` suits smooth functions;
        ``"matern52"`` and ``"matern32"`` allow rougher ones, twice and once
        differentiable, and need more outputs for the same error: about twice as many
        at ``in_features = 8``, more in higher dims (design 0014).
    lengthscale : float, default=None
        Initial lengthscale :math:`\ell > 0` of the kernel, in the units of the
        input. ``None`` means that :meth:`estimate_lengthscale_` sets it from the
        training features; ``forward`` raises until then.

    Attributes
    ----------
    kernel : str
        The kernel, as passed.
    frequencies : Tensor of shape (out_features // 2, in_features)
        Buffer: the frequencies at lengthscale 1, drawn from the spectral density of the
        kernel with orthogonal directions in blocks of ``in_features`` rows. Not
        trained.
    input_loc : Tensor of shape (in_features,)
        Buffer: the point subtracted from the input, 0 until
        :meth:`estimate_lengthscale_` sets it to the mean of the features. It keeps
        the phases small and does not change the kernel.
    lengthscale_rho : torch.nn.Parameter of shape ()
        The lengthscale before its softplus. Trained with the rest of the model;
        ``lengthscale_rho.requires_grad_(False)`` keeps it fixed.
    lengthscale_initialised : Tensor, dtype=bool
        Buffer: whether the lengthscale was passed, estimated or loaded.

    Raises
    ------
    ValueError
        If ``in_features`` is not a positive int, ``out_features`` is not an even
        positive int, ``kernel`` is not one of the three names, or ``lengthscale`` is
        not ``None`` or positive and finite.

    See Also
    --------
    SparseGPRegressionNormal : Its uncertainty returns to the prior far from the data.
    VariationalRegressionNormal : The Bayesian linear layer to put on top.
    PeriodicEmbeddings : Learned frequencies of each scalar column, for a backbone.

    Notes
    -----
    With :math:`R` = ``out_features``, frequencies :math:`\omega_i` drawn from the
    spectral density of the kernel, :math:`c` = ``input_loc`` and
    :math:`z_i = \omega_i^\top (x - c) / \ell`, the output is [1]_

    .. math::

        \phi(x) = \sqrt{\tfrac{2}{R}}
        \left[\cos z_1, \dots, \cos z_{R/2}, \sin z_1, \dots, \sin z_{R/2}\right],

    and

    .. math::

        \phi(x)^\top \phi(x') = \tfrac{2}{R} \sum_i \cos(z_i - z_i') \approx
        k(x, x') = \rho(\lVert x - x' \rVert / \ell).

    The kernels are, with :math:`r = \lVert x - x' \rVert / \ell` [2]_,

    .. math::

        \rho_{\text{rbf}}(r) = e^{-r^2 / 2}, \qquad
        \rho_{3/2}(r) = (1 + \sqrt{3} r) e^{-\sqrt{3} r}, \qquad
        \rho_{5/2}(r) = (1 + \sqrt{5} r + \tfrac53 r^2) e^{-\sqrt{5} r},

    and their spectral densities are a standard normal and a standard Student's t
    with :math:`2\nu` degrees of freedom, :math:`\nu = 3/2` or :math:`5/2`. Each
    frequency is a direction times a length drawn from that density. The directions
    are orthogonal within each block of ``in_features`` frequencies, the rows of a
    uniformly random orthogonal matrix [3]_, and the lengths independent, so every
    frequency keeps its distribution and the estimate stays unbiased. It is exact for
    :math:`x = x'` (every output has norm 1). With independent directions its variance
    would be :math:`\left(1 + k(2\Delta) - 2 k(\Delta)^2\right) / R` for
    :math:`\Delta = x - x'` [4]_. Orthogonal directions lower it at distances up to
    about two lengthscales: in design 0014, in mean square, by a factor of 5 for the
    RBF kernel at ``in_features = 8`` and of 10 to 20 at 64, and by 1.3 to 2 for the
    Matérn kernels, whose random lengths dominate the error. They change nothing for
    ``in_features = 1``. The Matérn kernels therefore need more outputs than the RBF
    for the same error: about twice as many at ``in_features = 8``, and more in higher
    dims, where the orthogonal directions help the RBF more.

    A linear layer with weights :math:`w \sim N(0, I)` on :math:`\phi` is a draw of
    a Gaussian process with this kernel and amplitude 1. A last-layer head on top
    therefore needs ``prior_scale=1.0``; its default assumes features of order 1
    each, :math:`\sqrt{R}` times larger.

    The frequencies are fixed, so the layer cannot fit the data by moving them,
    which is how a model with learned frequencies overfits. The lengthscale is one
    number, trained like the lengthscale of a Gaussian process. Its start matters:
    :meth:`estimate_lengthscale_` sets it to the mean distance between training
    features.

    Phases, cosines and sines are computed in at least float32 with autocast off,
    and returned in that dtype. Exported graphs use ``Sub``, ``MatMul``, ``Cos``,
    ``Sin`` and ``Concat``.

    References
    ----------
    .. [1] A. Rahimi and B. Recht, "Random features for large-scale kernel
       machines", Advances in Neural Information Processing Systems 20, 2007.
    .. [2] C. E. Rasmussen and C. K. I. Williams, "Gaussian Processes for Machine
       Learning", MIT Press, 2006, §4.2.1. :doi:`10.7551/mitpress/3206.001.0001`
    .. [3] F. X. Yu, A. T. Suresh, K. Choromanski, D. Holtmann-Rice and S. Kumar,
       "Orthogonal random features", Advances in Neural Information Processing
       Systems 29, 2016. :arxiv:`1610.09072`
    .. [4] D. J. Sutherland and J. Schneider, "On the error of random Fourier
       features", UAI 2015. :arxiv:`1506.02785`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> _ = torch.manual_seed(0)
    >>> features = kleros.layers.RandomFourierFeatures(
    ...     in_features=3, out_features=4096, lengthscale=1.0
    ... )
    >>> x = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    >>> with torch.no_grad():
    ...     phi = features(x)
    >>> phi.shape
    torch.Size([2, 4096])
    >>> (phi @ phi.T).round(decimals=1)  # exp(-1/2) = 0.61 off the diagonal
    tensor([[1.0000, 0.6000],
            [0.6000, 1.0000]])
    """

    frequencies: Tensor
    input_loc: Tensor
    lengthscale_initialised: Tensor

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        kernel: str = "rbf",
        lengthscale: float | None = None,
    ) -> None:
        super().__init__()
        name = "RandomFourierFeatures"
        if isinstance(in_features, bool) or not isinstance(in_features, int) or in_features < 1:
            raise ValueError(f"{name} needs an int in_features >= 1, got {in_features!r}")
        if (
            isinstance(out_features, bool)
            or not isinstance(out_features, int)
            or out_features < 2
            or out_features % 2
        ):
            fix = (
                f"; pass out_features={out_features + 1}"
                if isinstance(out_features, int) and out_features > 0
                else ""
            )
            raise ValueError(
                f"{name} needs an even int out_features >= 2, a cosine and a sine per "
                f"frequency, got {out_features!r}{fix}"
            )
        if lengthscale is not None and (
            isinstance(lengthscale, bool)
            or not isinstance(lengthscale, int | float)
            or not math.isfinite(lengthscale)
            or lengthscale <= 0
        ):
            raise ValueError(
                f"{name} needs a finite lengthscale > 0, or None to set it with "
                f"estimate_lengthscale_(features), got {lengthscale!r}"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.kernel = check_kernel(name, kernel)
        self._gain = math.sqrt(2.0 / out_features)
        self.register_buffer("frequencies", torch.empty(out_features // 2, in_features))
        self.register_buffer("input_loc", torch.zeros(in_features))
        self.register_buffer("lengthscale_initialised", torch.tensor(lengthscale is not None))
        start = 1.0 if lengthscale is None else max(float(lengthscale), 2 * FLOOR)
        self.lengthscale_rho = nn.Parameter(torch.tensor(_softplus_inverse(start)))
        # A Python mirror of lengthscale_initialised, so that forward can refuse to run
        # without a lengthscale without reading a tensor value (SPEC §8).
        self._lengthscale_ready = lengthscale is not None
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        r"""Draw new frequencies from the spectral density of the kernel.

        Each block of ``in_features`` frequencies has orthogonal directions: the rows
        of a uniformly random orthogonal matrix, from the QR decomposition of a
        standard normal matrix with the signs of the diagonal of R fixed. The lengths
        are independent: chi-distributed with ``in_features`` degrees of freedom for
        the RBF kernel, times :math:`\sqrt{2\nu / u}` with :math:`u \sim \chi^2_{2\nu}`
        for a Matérn kernel. The last block is cut to size. Drawn in float64 from the
        global generator. The lengthscale and ``input_loc`` are kept. The constructor
        calls it.

        See Also
        --------
        estimate_lengthscale_ : Sets the lengthscale and ``input_loc``.

        Examples
        --------
        >>> import kleros
        >>> features = kleros.layers.RandomFourierFeatures(
        ...     in_features=2, out_features=8, lengthscale=1.0
        ... )
        >>> features.reset_parameters()
        """
        n, D = self.frequencies.shape
        blocks, left = [], n
        while left > 0:
            # Reduced QR of a D x m Gaussian matrix: m orthonormal columns, uniformly
            # distributed once the signs of R's diagonal are fixed.
            m = min(D, left)
            q, r = torch.linalg.qr(torch.randn(D, m, dtype=torch.float64))
            blocks.append((q * torch.sign(torch.diagonal(r))).T)
            left -= m
        length = torch.randn(n, D, dtype=torch.float64).norm(dim=1)
        if self.kernel in NU:
            nu = torch.tensor(NU[self.kernel], dtype=torch.float64)
            u = 2 * torch.distributions.Gamma(nu, torch.ones_like(nu)).sample((n,))
            length = length * torch.sqrt(2 * nu / u)
        self.frequencies.copy_(torch.cat(blocks) * length[:, None])

    @property
    def lengthscale(self) -> Tensor:
        """Lengthscale of the kernel, a positive scalar tensor.

        It carries the gradient of ``lengthscale_rho``, so it is trained with the rest
        of the model. Call ``.item()`` for its value.

        Returns
        -------
        Tensor of shape ()
            ``softplus(lengthscale_rho)``, plus a floor of 1e-6.

        See Also
        --------
        estimate_lengthscale_ : Sets it from the training features.

        Examples
        --------
        >>> import kleros
        >>> features = kleros.layers.RandomFourierFeatures(
        ...     in_features=2, out_features=8, lengthscale=0.5
        ... )
        >>> round(features.lengthscale.item(), 4)
        0.5
        """
        return F.softplus(self.lengthscale_rho) + FLOOR

    def _call_repr(self) -> str:
        return (
            f"RandomFourierFeatures(in_features={self.in_features}, "
            f"out_features={self.out_features})"
        )

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._lengthscale_ready = bool(self.lengthscale_initialised)

    @torch.no_grad()
    def estimate_lengthscale_(
        self, features: Tensor, generator: torch.Generator | None = None
    ) -> Self:
        """Set the lengthscale and ``input_loc`` from the training features.

        The lengthscale becomes the mean distance between at most 1000 rows, drawn
        without replacement, and ``input_loc`` the mean of all rows, both computed in
        float64. Call it once, before training, under no gradient, with the tensor
        that the layer will receive: the training inputs, or the output of the
        backbone on them. Calling it again replaces both.

        Parameters
        ----------
        features : Tensor of shape (N, in_features)
            Inputs of the layer for training rows, with ``N >= 2``.
        generator : torch.Generator, default=None
            Source of the draw of the rows. ``None`` means the global one.

        Returns
        -------
        RandomFourierFeatures
            The layer itself.

        Raises
        ------
        ValueError
            If ``features`` is not of shape ``(N, in_features)`` with ``N >= 2``,
            holds NaN or infinite values, or all its rows are equal.

        See Also
        --------
        SparseGPRegressionNormal.init_inducing_ : Starts its lengthscale the same way.

        Notes
        -----
        The mean distance suits features that form one cloud. For features in
        well-separated clusters it is the distance between clusters, which is too
        long for a function that varies within them: training shortens it, slowly.
        Pass a shorter ``lengthscale`` to the constructor in that case.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> features = kleros.layers.RandomFourierFeatures(
        ...     in_features=1, out_features=8
        ... )
        >>> x_train = torch.tensor([[0.0], [3.0], [6.0]])
        >>> features = features.estimate_lengthscale_(x_train)
        >>> round(features.lengthscale.item(), 4)  # distances 3, 3 and 6
        4.0
        >>> features.input_loc
        tensor([3.])
        """
        name, D = self._call_repr(), self.in_features
        if not isinstance(features, Tensor) or features.ndim != 2 or features.shape[1] != D:
            got = list(features.shape) if isinstance(features, Tensor) else type(features).__name__
            raise ValueError(
                f"{name}.estimate_lengthscale_ expects features of shape [N, in_features] = "
                f"[N, {D}], got {got}; pass the inputs of the layer for a sample of training "
                "rows, e.g. backbone(x_train)"
            )
        n = features.shape[0]
        if n < 2:
            raise ValueError(
                f"{name}.estimate_lengthscale_ needs at least 2 rows to measure a distance, "
                f"got {n}; pass more training rows"
            )
        rows = features.detach()
        if not bool(torch.isfinite(rows).all()):
            raise ValueError(
                f"{name}.estimate_lengthscale_ got features that are not finite; impute or "
                "drop the rows with NaN or infinite values"
            )
        pick = torch.randperm(n, generator=generator)[:LENGTHSCALE_ROWS].to(rows.device)
        ell = float(torch.pdist(rows[pick].double()).mean())
        if not ell > 0:
            raise ValueError(
                f"{name}.estimate_lengthscale_ got features that are all equal, so no "
                "distance sets a lengthscale; check the layers before this one and their "
                "inputs"
            )
        self.input_loc.copy_(rows.double().mean(0))
        self.lengthscale_rho.fill_(_softplus_inverse(max(ell, 2 * FLOOR)))
        self.lengthscale_initialised.fill_(True)
        self._lengthscale_ready = True
        return self

    def forward(self, x: Tensor) -> Tensor:
        """Map the input to its random Fourier features.

        Subtracts ``input_loc``, projects on the frequencies divided by the lengthscale,
        and returns the cosines and the sines of the projections, in at least float32.
        No mode changes the output, and nothing is drawn.

        Parameters
        ----------
        x : Tensor of shape (*batch_shape, in_features)
            Input, in the units the lengthscale was set in.

        Returns
        -------
        Tensor of shape (*batch_shape, out_features)
            The cosines, then the sines, scaled so that every row has norm 1, in
            ``torch.promote_types(x.dtype, torch.float32)``, or the dtype of the
            buffers if wider.

        Raises
        ------
        ValueError
            If the last dim of ``x`` is not ``in_features``, or the layer has no
            lengthscale yet.

        See Also
        --------
        estimate_lengthscale_ : Sets the lengthscale before the first call.

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> features = kleros.layers.RandomFourierFeatures(
        ...     in_features=3, out_features=16, lengthscale=2.0
        ... )
        >>> phi = features(torch.randn(4, 5, 3))
        >>> phi.shape
        torch.Size([4, 5, 16])
        >>> bool(torch.allclose(phi.norm(dim=-1), torch.ones(4, 5)))
        True
        """
        if not isinstance(x, Tensor) or x.ndim < 1 or x.shape[-1] != self.in_features:
            got = list(x.shape) if isinstance(x, Tensor) else type(x).__name__
            fix = (
                f"build the layer with in_features={got[-1]}"
                if isinstance(got, list) and got
                else "pass a tensor whose last dim is the features"
            )
            raise ValueError(
                f"{self._call_repr()} expects x of shape [B..., in_features] = "
                f"[B..., {self.in_features}], got {got}; {fix}"
            )
        if not self._lengthscale_ready:
            raise ValueError(
                f"{self._call_repr()} has no lengthscale yet; call "
                "estimate_lengthscale_(features) with the inputs of the layer for training "
                "rows before training, pass lengthscale= to the constructor, or load a "
                "state_dict that holds one"
            )
        dtype = compute_dtype(x.dtype, self.frequencies.dtype)
        with autocast_off(x.device.type):
            scaled = self.frequencies.to(dtype) / self.lengthscale.to(dtype)
            phase = (x.to(dtype) - self.input_loc.to(dtype)) @ scaled.T
            return self._gain * torch.cat([torch.cos(phase), torch.sin(phase)], -1)

    def extra_repr(self) -> str:
        """Return the sizes and the lengthscale shown by ``repr``."""
        ell = f"{self.lengthscale.item():g}" if self._lengthscale_ready else "None"
        kernel = "" if self.kernel == "rbf" else f", kernel={self.kernel!r}"
        return (
            f"in_features={self.in_features}, out_features={self.out_features}{kernel}, "
            f"lengthscale={ell}"
        )
