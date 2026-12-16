"""Private base of the label heads with temperature scaling (design 0029)."""

import math
from collections.abc import Callable, Sequence
from typing import Self

import torch
from torch import Tensor

from kleros._typing import Params
from kleros.layers.heads._base import DistributionHead, ParamSpec, _expand_per_element, _shape_str

# The fit doubles 1 / T from 1 while the NLL still decreases; past this value (T below
# 2**-30, about 1e-9) the logits separate the targets and the NLL has no minimum.
_MAX_INVERSE_TEMPERATURE = 2.0**30
# Newton iterations after the bracket; each one is a pass over the data.
_MAX_STEPS = 100
# Relative step of 1 / T below which the fit stops.
_STEP_TOL = 1e-12


def _temperature_buffer(value: float, head: str) -> Tensor:
    """Check a constructor ``temperature`` and return its float32 buffer of shape ()."""
    t = float("nan") if isinstance(value, bool) else float(value)
    if not (math.isfinite(t) and t > 0):
        raise ValueError(
            f"{head} needs a finite temperature > 0, got {value!r}; pass 1.0 for no scaling, "
            "or fit it on held-out data with fit_temperature_"
        )
    return torch.tensor(t, dtype=torch.float32)


def _inverse_temperature(derivatives: Callable[[float], tuple[float, float]], head: str) -> float:
    """Return the minimiser ``b > 0`` of a convex NLL in ``b = 1 / T``.

    ``derivatives(b)`` returns the first and second derivative of the mean NLL at ``b``. The
    root of the first is bracketed by doubling ``b`` from 1, then found by Newton's method,
    with a bisection step whenever Newton leaves the bracket.
    """
    g0, _ = derivatives(0.0)
    if not g0 < 0:
        raise ValueError(
            f"{head}.fit_temperature_ found that the NLL only decreases as the temperature "
            "grows: on these targets the logits predict no better than equal probabilities, "
            "or predict the opposite of y. Check that raw and y belong to the same rows of "
            "held-out data"
        )
    lo, hi = 0.0, 1.0
    g, _ = derivatives(hi)
    while not g > 0:
        lo, hi = hi, 2 * hi
        if hi > _MAX_INVERSE_TEMPERATURE:
            raise ValueError(
                f"{head}.fit_temperature_ found that the NLL still decreases at temperature "
                f"{1 / _MAX_INVERSE_TEMPERATURE:.1e}: the logits separate these targets "
                "perfectly, so the fit would set every probability to 0 or 1. Fit on more "
                "held-out data, or pass temperature= to the constructor"
            )
        g, _ = derivatives(hi)
    b = 0.5 * (lo + hi)
    for _ in range(_MAX_STEPS):
        g, h = derivatives(b)
        if g == 0:
            break
        if g < 0:
            lo = b
        else:
            hi = b
        newton = b - g / h if h > 0 else math.nan
        nxt = newton if lo < newton < hi else 0.5 * (lo + hi)
        done = abs(nxt - b) <= _STEP_TOL * b
        b = nxt
        if done:
            break
    return b


class _TemperatureHead(DistributionHead):
    """A head whose one distribution parameter ``logits`` is divided by ``temperature``.

    Subclasses compute the logits at temperature 1 in ``_untempered_logits`` and the
    derivatives of their mean NLL in ``1 / T`` in ``_nll_derivatives``.
    """

    temperature: Tensor

    def __init__(self, *, event_shape: int | Sequence[int] = (), temperature: float = 1.0) -> None:
        super().__init__(event_shape=event_shape)
        self.register_buffer("temperature", _temperature_buffer(temperature, type(self).__name__))

    def _untempered_logits(self, raw: Tensor) -> Tensor:
        """Return ``logits`` at temperature 1: the constraint step, and a link if any."""
        return super()._unit_params(raw)["logits"]

    def _unit_params(self, raw: Tensor) -> Params:
        logits = self._untempered_logits(raw)
        return {"logits": logits / self.temperature.to(dtype=logits.dtype, device=logits.device)}

    def _raw_from_init(
        self, name: str, value: Tensor, spec: ParamSpec, *, is_probs: bool
    ) -> Tensor:
        logits = super()._raw_from_init(name, value, spec, is_probs=is_probs)
        return logits * self.temperature.to(dtype=logits.dtype, device=logits.device)

    def _nll_derivatives(self, logits: Tensor, y: Tensor) -> Callable[[float], tuple[float, float]]:
        """Return ``b -> (d/db, d²/db²)`` of the mean NLL of ``y`` under ``b * logits``.

        ``logits`` holds the observed elements, of shape ``(n, *logits.shape[1:])``, and ``y``
        their targets, of shape ``(n,)``, both float64.
        """
        raise NotImplementedError

    @torch.no_grad()
    def fit_temperature_(self, raw: Tensor, y: Tensor, mask: Tensor | None = None) -> Self:
        r"""Set ``temperature`` to minimise the NLL of held-out targets.

        Temperature scaling [1]_ recalibrates a trained classifier: the logits are divided
        by one scalar :math:`T > 0`, fitted on held-out data while the network stays fixed.
        :math:`T > 1` softens overconfident probabilities and :math:`T < 1` sharpens
        underconfident ones. The order of the classes, and so the most probable class, does
        not change. The fit takes the raw network output, so it does not depend on the
        current ``temperature``, and fitting twice gives the same value.

        Read more in the :ref:`User Guide <temperature-scaling>`.

        Parameters
        ----------
        raw : Tensor of shape (*N, input_size)
            Output of the projection that feeds the head, on held-out rows, never on the
            training rows, where the network is overconfident by construction.
        y : Tensor of shape (*N, *event_shape)
            Targets of the same rows. NaN marks an unobserved entry.
        mask : Tensor of shape (*N,) or (*N, *event_shape), dtype=bool, default=None
            ``True`` marks observed entries. ``None`` means all observed.

        Returns
        -------
        Self
            The head, with its ``temperature`` buffer set.

        Raises
        ------
        TypeError
            If ``mask`` is not bool.
        ValueError
            If ``raw`` or ``y`` has the wrong shape, ``raw`` is not finite on an observed
            entry, an observed target is outside the support, no entry is observed, the
            logits predict no better than equal probabilities (no finite temperature
            minimises the NLL), or they separate the targets perfectly (the NLL decreases
            down to temperature 1e-9).

        See Also
        --------
        kleros.metrics.reliability : Check the calibration before and after the fit.

        Notes
        -----
        With :math:`\ell_i` the logits at temperature 1 of the :math:`n` observed elements
        and :math:`b = 1 / T`, the fit minimises the mean NLL

        .. math::

            f(b) = -\frac{1}{n} \sum_i \log p(y_i \mid b \, \ell_i),

        which is convex in :math:`b`: its second derivative is the mean variance of
        :math:`\ell_i` under the predicted distribution. The root of :math:`f'` is
        bracketed by doubling :math:`b` from 1, then found by Newton's method in float64,
        with a bisection step whenever Newton leaves the bracket, until a step changes
        :math:`b` by less than :math:`10^{-12} b`. Every step is one pass over the data.
        For the Bernoulli head the temperature divides ``logits``, after the link, so
        that the fit is convex for every link.

        References
        ----------
        .. [1] Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration
           of modern neural networks. In Proceedings of the 34th International Conference
           on Machine Learning, 1321-1330. :arxiv:`1706.04599`

        Examples
        --------
        >>> import torch
        >>> import kleros
        >>> g = torch.Generator().manual_seed(0)
        >>> head = kleros.layers.IndependentCategorical(num_categories=3)
        >>> raw = 3 * torch.randn(5000, 3, generator=g)  # overconfident logits
        >>> y = torch.multinomial(torch.softmax(raw / 2, -1), 1, generator=g)[:, 0]
        >>> head.fit_temperature_(raw, y).temperature.round(decimals=1)
        tensor(2.)
        """
        name = type(self).__name__
        if raw.ndim < 2 or raw.shape[-1] != self.input_size:
            raise ValueError(
                f"{name}.fit_temperature_ expects raw of shape [N..., input_size] = "
                f"[N..., {self.input_size}] with at least one sample dim, got "
                f"{_shape_str(raw.shape)}"
            )
        batch = tuple(raw.shape[:-1])
        y64 = self._check_y(y.detach(), batch, torch.float64, "fit_temperature_")
        e = len(self.event_shape)
        observed = ~torch.isnan(y64)
        if mask is not None:
            observed = observed & _expand_per_element(mask, tuple(y64.shape), e, "mask")
        y64 = torch.where(observed, y64, torch.zeros_like(y64))
        if bool((observed & ~self._in_support(y64)).any()):
            raise ValueError(
                f"{name}.fit_temperature_ found observed targets outside the support; check y, "
                "or mask those entries"
            )
        if not bool(observed.any()):
            raise ValueError(f"{name}.fit_temperature_ found no observed target; check mask")
        logits = self._untempered_logits(raw.detach().to(torch.float64))[observed]
        if not bool(torch.isfinite(logits).all()):
            raise ValueError(
                f"{name}.fit_temperature_ found non-finite values in raw on observed rows; "
                "check the network output, or mask those rows"
            )
        b = _inverse_temperature(self._nll_derivatives(logits, y64[observed]), name)
        self.temperature.fill_(1 / b)
        return self
