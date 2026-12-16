"""Evaluation of predictive distributions: calibration diagnostics and proper scores.

A head trained by a proper score can still be wrong in a way the score does not name:
too narrow, too wide, biased, with the wrong tails or the wrong dependence between
targets. These functions take a head, its distribution parameters and held-out targets,
and measure *calibration* (do the predicted probabilities match the observed
frequencies?) and *sharpness* (how concentrated are the predictions?). Among calibrated
forecasts, prefer the sharpest. The log score and the CRPS are methods of the heads:
:meth:`~kleros.layers.DistributionHead.nll` and :meth:`~kleros.layers.DistributionHead.crps`.

Every function runs eagerly, on the evaluation path only: none is exported or used in
training. Scores are in the units of ``y`` and are returned per element or per row, so
masks and weights are a mean over the selected entries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from kleros._typing import Params
from kleros.layers.heads._base import DistributionHead, _dtype_of
from kleros.layers.heads.bernoulli import IndependentBernoulli
from kleros.layers.heads.ordinal_logistic import IndependentOrdinalLogistic
from kleros.layers.heads.vonmises import IndependentVonMises

__all__ = [
    "coverage",
    "energy_score",
    "interval_score",
    "pit",
    "quantile_score",
    "reliability",
    "variogram_score",
]

# Elements of the largest intermediate tensor of a chunked computation.
_CHUNK = 1 << 24


def _check(head: DistributionHead, p: Params, y: Tensor, name: str) -> tuple[Params, Tensor]:
    """Check the distribution parameters and the targets as the head's methods do."""
    if not isinstance(head, DistributionHead):
        raise TypeError(
            f"kleros.metrics.{name} takes the head object as its first argument, e.g. "
            f"{name}(head, params, y), got {type(head).__name__}"
        )
    p, batch = head._check_params(p)
    return p, head._check_y(y, batch, _dtype_of(p), name)


def _check_levels(
    name: str, arg: str, levels: float | Sequence[float], meaning: str
) -> list[float]:
    """Return the levels as floats in (0, 1), distinct; one float is a list of one."""
    if isinstance(levels, int | float):
        levels = [levels]
    out = [float(level) for level in levels]
    if not out or any(not 0.0 < level < 1.0 for level in out) or len(set(out)) != len(out):
        raise ValueError(
            f"kleros.metrics.{name} needs distinct {arg} in (0, 1), {meaning}, e.g. "
            f"{arg}=(0.5, 0.9), got {list(levels)}"
        )
    return out


def _check_count(name: str, arg: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"kleros.metrics.{name} needs an int {arg} >= {minimum}, got {value!r}")
    return value


def _member(head: DistributionHead) -> DistributionHead:
    """Return the member head of an ensemble average, or the head itself."""
    member = getattr(head, "member", None)
    return member if isinstance(member, DistributionHead) else head


def _is_nominal(head: DistributionHead) -> bool:
    """Whether the head predicts class labels without an order."""
    inner = _member(head)
    return hasattr(inner, "probs") and not isinstance(inner, IndependentOrdinalLogistic)


def pit(
    head: DistributionHead, p: Params, y: Tensor, *, generator: torch.Generator | None = None
) -> Tensor:
    r"""Compute the probability integral transform of each target, randomised at atoms.

    For a calibrated model the values are uniform on ``[0, 1]``: a histogram of them is
    flat. A U shape means the predictive distributions are too narrow, a hump that
    they are too wide, and a slope that they are biased.

    Read more in the :ref:`User Guide <metrics>`.

    Parameters
    ----------
    head : DistributionHead
        The head that returned ``p``.
    p : dict of str to Tensor
        Distribution parameters returned by the head.
    y : Tensor of shape (*batch_shape, *event_shape)
        Observed targets in original units.
    generator : torch.Generator, default=None
        Source of the uniform draws at atoms, on the device of ``p``. ``None`` uses the
        global generator.

    Returns
    -------
    Tensor of shape (*batch_shape, *event_shape)
        Values in ``[0, 1]``.

    Raises
    ------
    NotImplementedError
        For heads without a cdf: nominal (categorical), directional and matrix heads.
    ValueError
        If a target of a right-censored head is censored, or the shapes do not match.

    See Also
    --------
    coverage : The same question asked of central intervals.
    kleros.layers.DistributionHead.cdf_below : ``P(Y < y)``, the lower end at an atom.

    Notes
    -----
    The PIT is :math:`F(y)` [1]_. Where the distribution has an atom at :math:`y`
    (counts, labels, the bounds of a censored head, the zero of a hurdle) :math:`F(y)`
    alone is not uniform even for the true model, so the value is drawn uniformly
    between :math:`F(y^-) = P(Y < y)` and :math:`F(y)` [2]_. Off the atoms the two are
    equal and no randomness enters.

    For a right-censored target the event happened after :math:`y`, and :math:`F(y)`
    is not its PIT; pass only the uncensored targets.

    References
    ----------
    .. [1] Dawid, A. P. (1984). Present position and potential developments: some
       personal views. Statistical theory: the prequential approach. *Journal of the
       Royal Statistical Society A*, 147(2), 278--292. :doi:`10.2307/2981683`
    .. [2] Czado, C., Gneiting, T. and Held, L. (2009). Predictive model assessment for
       count data. *Biometrics*, 65(4), 1254--1261.
       :doi:`10.1111/j.1541-0420.2009.01191.x`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentPoisson()
    >>> p = {"rate": torch.full((4,), 3.0)}
    >>> g = torch.Generator().manual_seed(0)
    >>> u = kleros.metrics.pit(head, p, torch.tensor([0.0, 2.0, 3.0, 9.0]), generator=g)
    >>> u.shape, bool(((u >= 0) & (u <= 1)).all())
    (torch.Size([4]), True)
    """
    p, y = _check(head, p, y, "pit")
    censored = p.get("uncensored")
    if censored is not None and bool((censored == 0).any()):
        count = int((censored == 0).sum())
        raise ValueError(
            f"kleros.metrics.pit needs targets observed at y, got {count} right-censored "
            f"targets (uncensored=0) for {type(head).__name__}: F(y) is not their PIT. "
            "Pass the uncensored rows only, e.g. keep = params['uncensored'] == 1, then "
            "pit(head, {k: v[keep] for k, v in params.items()}, y[keep])"
        )
    upper = head.cdf(p, y)
    lower = head.cdf_below(p, y)
    u = torch.rand(upper.shape, generator=generator, dtype=upper.dtype, device=upper.device)
    return lower + u * (upper - lower)


def coverage(
    head: DistributionHead, p: Params, y: Tensor, *, levels: float | Sequence[float]
) -> Tensor:
    r"""Check whether each target lies in the central intervals of its prediction.

    The mean over targets estimates the coverage of each level, which should be close to
    the level itself; the mean width of the same intervals measures sharpness.

    Read more in the :ref:`User Guide <metrics>`.

    Parameters
    ----------
    head : DistributionHead
        The head that returned ``p``.
    p : dict of str to Tensor
        Distribution parameters returned by the head.
    y : Tensor of shape (*batch_shape, *event_shape)
        Observed targets in original units.
    levels : float or sequence of float
        Probabilities of the central intervals, distinct, in ``(0, 1)``.

    Returns
    -------
    Tensor of shape (*batch_shape, *event_shape, len(levels)), dtype=bool
        ``True`` where ``Q((1 - level) / 2) <= y <= Q((1 + level) / 2)``; the last dim
        has size 1 for one float ``levels``.

    Raises
    ------
    NotImplementedError
        For heads without quantiles: nominal, directional and matrix heads.
    ValueError
        If a level is not in ``(0, 1)``, the levels repeat, or the shapes do not match.

    See Also
    --------
    interval_score : A proper score of the same intervals.
    pit : The calibration of the whole distribution.

    Notes
    -----
    The interval is closed, so for a discrete target it holds at least ``level`` of
    the probability and its coverage may exceed the level; that excess is not
    miscalibration. For :class:`~kleros.layers.IndependentVonMises` the interval is an
    arc centred on the mean direction, which may cross the cut at :math:`\pm\pi`; the
    target is compared on the same branch of the circle. The quantiles are those of
    :meth:`~kleros.layers.DistributionHead.quantiles`, as accurate as the head's
    Notes state.

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal()
    >>> p = {"loc": torch.zeros(3), "scale": torch.ones(3)}
    >>> kleros.metrics.coverage(head, p, torch.tensor([0.0, 1.0, 3.0]), levels=(0.5, 0.9))
    tensor([[ True,  True],
            [False,  True],
            [False, False]])
    """
    p, y = _check(head, p, y, "coverage")
    lv = _check_levels("coverage", "levels", levels, "the probability of each central interval")
    q = head.quantiles(p, [(1 - level) / 2 for level in lv] + [(1 + level) / 2 for level in lv])
    lo, hi = q[..., : len(lv)], q[..., len(lv) :]
    target = head._quantile_frame(p, y)[..., None]
    return (lo <= target) & (target <= hi)


def interval_score(head: DistributionHead, p: Params, y: Tensor, *, level: float) -> Tensor:
    r"""Compute the interval score of the central interval of one level.

    A proper score of an interval: its width plus a penalty, proportional to the
    distance, for each target outside it. Lower is better, in the units of ``y``.

    Read more in the :ref:`User Guide <metrics>`.

    Parameters
    ----------
    head : DistributionHead
        The head that returned ``p``.
    p : dict of str to Tensor
        Distribution parameters returned by the head.
    y : Tensor of shape (*batch_shape, *event_shape)
        Observed targets in original units.
    level : float
        Probability of the central interval, in ``(0, 1)``.

    Returns
    -------
    Tensor of shape (*batch_shape, *event_shape)
        The score of each element.

    Raises
    ------
    NotImplementedError
        For heads without quantiles: nominal, directional and matrix heads.
    ValueError
        If ``level`` is not in ``(0, 1)`` or the shapes do not match.

    See Also
    --------
    coverage : Whether each target lies in the interval.
    quantile_score : The score of single quantiles.

    Notes
    -----
    With :math:`\alpha = 1 - \text{level}` and the interval :math:`[l, u]` between the
    quantiles at :math:`\alpha / 2` and :math:`1 - \alpha / 2`, the score is [1]_

    .. math::

        S(l, u; y) = (u - l) + \frac{2}{\alpha} (l - y) \mathbb{1}\{y < l\}
                     + \frac{2}{\alpha} (y - u) \mathbb{1}\{y > u\}.

    It is minimised in expectation by the true quantiles, so a model cannot improve
    it by widening or narrowing its intervals away from them.

    References
    ----------
    .. [1] Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
       prediction, and estimation. *Journal of the American Statistical Association*,
       102(477), 359--378. :doi:`10.1198/016214506000001437`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal()
    >>> p = {"loc": torch.zeros(2), "scale": torch.ones(2)}
    >>> kleros.metrics.interval_score(head, p, torch.tensor([0.0, 3.0]), level=0.9).round(
    ...     decimals=2
    ... )
    tensor([ 3.2900, 30.3900])
    """
    p, y = _check(head, p, y, "interval_score")
    if not isinstance(level, int | float) or isinstance(level, bool) or not 0 < level < 1:
        raise ValueError(
            "kleros.metrics.interval_score needs one level in (0, 1), the probability of the "
            f"central interval, e.g. level=0.9, got {level!r}"
        )
    lv = float(level)
    alpha = 1 - lv
    q = head.quantiles(p, (alpha / 2, 1 - alpha / 2))
    lo, hi = q[..., 0], q[..., 1]
    y = head._quantile_frame(p, y)
    below = (lo - y).clamp(min=0)
    above = (y - hi).clamp(min=0)
    return (hi - lo) + (2 / alpha) * (below + above)


def quantile_score(
    head: DistributionHead, p: Params, y: Tensor, *, qs: float | Sequence[float]
) -> Tensor:
    r"""Compute the quantile (pinball) score of the predicted quantiles at levels ``qs``.

    A proper score of each quantile: lower is better, in the units of ``y``. Averaged
    over targets, it says at which levels a model is accurate, for example in the
    tails only.

    Read more in the :ref:`User Guide <metrics>`.

    Parameters
    ----------
    head : DistributionHead
        The head that returned ``p``.
    p : dict of str to Tensor
        Distribution parameters returned by the head.
    y : Tensor of shape (*batch_shape, *event_shape)
        Observed targets in original units.
    qs : float or sequence of float
        Levels in ``(0, 1)``, distinct.

    Returns
    -------
    Tensor of shape (*batch_shape, *event_shape, len(qs))
        The score of each element at each level; the last dim has size 1 for one
        float ``qs``.

    Raises
    ------
    NotImplementedError
        For heads without quantiles: nominal, directional and matrix heads.
    ValueError
        If a level is not in ``(0, 1)``, the levels repeat, or the shapes do not match.

    See Also
    --------
    interval_score : The score of a central interval, two quantiles at once.
    kleros.layers.DistributionHead.crps : The integral of this score over all levels.

    Notes
    -----
    With :math:`Q_\tau` the predicted quantile at level :math:`\tau`, the score is
    :math:`\rho_\tau(y - Q_\tau)` with :math:`\rho_\tau(d) = d \, (\tau - \mathbb{1}\{d
    < 0\})` [1]_. Its integral over the levels is half the CRPS:
    :math:`\text{CRPS}(F, y) = 2 \int_0^1 \rho_\tau(y - Q_\tau) \, d\tau`.

    References
    ----------
    .. [1] Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
       prediction, and estimation. *Journal of the American Statistical Association*,
       102(477), 359--378. :doi:`10.1198/016214506000001437`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal()
    >>> p = {"loc": torch.zeros(1), "scale": torch.ones(1)}
    >>> kleros.metrics.quantile_score(head, p, torch.tensor([1.0]), qs=(0.1, 0.5, 0.9))
    tensor([[0.2282, 0.5000, 0.0282]])
    """
    p, y = _check(head, p, y, "quantile_score")
    levels = _check_levels("quantile_score", "qs", qs, "the levels of the quantiles")
    q = head.quantiles(p, levels)
    tau = torch.tensor(levels, dtype=q.dtype, device=q.device)
    d = head._quantile_frame(p, y)[..., None] - q
    return torch.maximum(tau * d, (tau - 1) * d)


def _sample_rows(
    head: DistributionHead,
    p: Params,
    y: Tensor,
    name: str,
    num_samples: int,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    """Draw ``num_samples`` samples; return them ``[m, rows, d]`` and ``y`` ``[rows, d]``."""
    if _is_nominal(head):
        raise NotImplementedError(
            f"kleros.metrics.{name} needs targets with a distance, got class labels without "
            f"an order from {type(head).__name__}. Use head.nll (the log score) or "
            "kleros.metrics.reliability"
        )
    if isinstance(_member(head), IndependentVonMises):
        raise NotImplementedError(
            f"kleros.metrics.{name} measures differences on the real line, got angles from "
            "IndependentVonMises, whose difference wraps around the circle. Use head.nll, "
            "kleros.metrics.pit, kleros.metrics.coverage or kleros.metrics.interval_score"
        )
    x = head.sample(p, (num_samples,), generator=generator)
    d = math.prod(head.event_shape)
    return x.reshape(num_samples, -1, d).double(), y.reshape(-1, d).double()


def energy_score(
    head: DistributionHead,
    p: Params,
    y: Tensor,
    *,
    num_samples: int = 100,
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Estimate the energy score of each target vector from samples.

    A proper score of a multivariate distribution, which rewards the right dependence
    between the elements of a target as well as the right marginals. Lower is better,
    in the units of ``y``. For a scalar target it is the CRPS.

    Read more in the :ref:`User Guide <metrics>`.

    Parameters
    ----------
    head : DistributionHead
        The head that returned ``p``.
    p : dict of str to Tensor
        Distribution parameters returned by the head.
    y : Tensor of shape (*batch_shape, *event_shape)
        Observed targets in original units.
    num_samples : int, default=100
        Samples drawn per row, at least 2.
    generator : torch.Generator, default=None
        Source of the samples. ``None`` uses the global generator.

    Returns
    -------
    Tensor of shape batch_shape
        The estimated score of each row.

    Raises
    ------
    NotImplementedError
        For nominal heads, whose labels have no distance, and for
        :class:`~kleros.layers.IndependentVonMises`, whose angles wrap around.
    ValueError
        If ``num_samples < 2`` or the shapes do not match.

    See Also
    --------
    variogram_score : Proposed to discriminate between correlations better.
    kleros.layers.DistributionHead.crps : The closed form for scalar targets.

    Notes
    -----
    With :math:`X, X'` independent draws of the predictive distribution [1]_,

    .. math::

        \text{ES}(F, y) = \mathbb{E} \|X - y\| - \tfrac{1}{2} \mathbb{E} \|X - X'\|.

    The estimate from :math:`m` samples divides the sum over pairs by
    :math:`m(m - 1)`, which makes it unbiased; dividing by :math:`m^2` overstates the
    score, by 6 % at :math:`m = 10` for a normal forecast. Its noise per row falls as
    :math:`1/\sqrt{m}`: a relative standard deviation of about 0.14 at
    :math:`m = 50` and 0.07 at 200 (design 0025). Event dims are flattened, so a
    matrix target uses the Frobenius norm. The cost per row is :math:`O(m^2 d)`.

    The score is infinite where :math:`\mathbb{E} \|X\|` is, as for
    :class:`~kleros.layers.IndependentLevy`, whose CRPS is infinite too: the estimate
    from samples is then finite but has nothing to estimate. For that head it grows
    with the number of samples, its median over rows as :math:`(4c/\pi) \log m` with
    :math:`c` the scale (the largest of :math:`m` draws is of the order of
    :math:`c m^2`, and :math:`(1 - F(x))^2 \approx 2c / (\pi x)`), while a few rows
    with extreme draws dominate its mean: it ranks models by ``num_samples`` and by
    those rows. Compare such models with the NLL, the PIT and coverage instead.

    References
    ----------
    .. [1] Gneiting, T., Stanberry, L. I., Grimit, E. P., Held, L. and Johnson, N. A.
       (2008). Assessing probabilistic forecasts of multivariate quantities, with an
       application to ensemble predictions of surface winds. *TEST*, 17(2), 211--235.
       :doi:`10.1007/s11749-008-0114-x`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=2)
    >>> p = {"loc": torch.zeros(5, 2), "scale": torch.ones(5, 2)}
    >>> g = torch.Generator().manual_seed(0)
    >>> kleros.metrics.energy_score(head, p, torch.zeros(5, 2), generator=g).shape
    torch.Size([5])
    """
    p, y = _check(head, p, y, "energy_score")
    m = _check_count("energy_score", "num_samples", num_samples, 2)
    x, t = _sample_rows(head, p, y, "energy_score", m, generator)
    near = torch.linalg.vector_norm(x - t, dim=-1).mean(0)
    if x.shape[-1] == 1:  # sum_ij |x_i - x_j| = 2 sum_k (2k - m - 1) x_(k), sorted
        xs = x[..., 0].sort(0).values
        k = torch.arange(1, m + 1, dtype=xs.dtype, device=xs.device)[:, None]
        pairs = 2 * ((2 * k - m - 1) * xs).sum(0)
    else:
        rows = x.transpose(0, 1)  # [rows, m, d]
        step = max(1, _CHUNK // (m * m))
        chunks = [torch.cdist(c, c).sum((-1, -2)) for c in torch.split(rows, step)]
        pairs = torch.cat(chunks) if chunks else near.new_zeros(0)
    score: Tensor = near - pairs / (2 * m * (m - 1))
    return score.reshape(y.shape[: y.ndim - len(head.event_shape)]).to(_dtype_of(p))


def variogram_score(
    head: DistributionHead,
    p: Params,
    y: Tensor,
    *,
    order: float = 0.5,
    num_samples: int = 100,
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Estimate the variogram score of each target vector from samples.

    A proper score that compares the differences between the elements of a target with
    the differences the model predicts. It was proposed because :func:`energy_score`
    discriminates poorly between correlations [1]_; it is blind to a shift common to all
    elements, so use both. Lower is better.

    Read more in the :ref:`User Guide <metrics>`.

    Parameters
    ----------
    head : DistributionHead
        The head that returned ``p``.
    p : dict of str to Tensor
        Distribution parameters returned by the head.
    y : Tensor of shape (*batch_shape, *event_shape)
        Observed targets in original units, at least two elements per row.
    order : float, default=0.5
        The power :math:`p > 0` of the absolute differences.
    num_samples : int, default=100
        Samples drawn per row, at least 1.
    generator : torch.Generator, default=None
        Source of the samples. ``None`` uses the global generator.

    Returns
    -------
    Tensor of shape batch_shape
        The estimated score of each row.

    Raises
    ------
    NotImplementedError
        For nominal heads, whose labels have no distance, and for
        :class:`~kleros.layers.IndependentVonMises`, whose angles wrap around.
    ValueError
        If a row has fewer than two elements, ``order <= 0``, ``num_samples < 1``, or
        the shapes do not match.

    See Also
    --------
    energy_score : A proper score of the whole distribution.

    Notes
    -----
    Over the pairs :math:`i < j` of elements [1]_,

    .. math::

        \text{VS}_p(F, y) = \sum_{i < j} \left(|y_i - y_j|^p
            - \mathbb{E} |X_i - X_j|^p\right)^2,

    with the expectation estimated by the mean over the samples. Its unit is that of
    ``y`` to the power :math:`2p`. The default :math:`p = 0.5` is the choice of [1]_,
    which discriminates best in their study. Event dims are flattened; the cost per
    row is :math:`O(m d^2)`.

    References
    ----------
    .. [1] Scheuerer, M. and Hamill, T. M. (2015). Variogram-based proper scoring rules
       for probabilistic forecasts of multivariate quantities. *Monthly Weather
       Review*, 143(4), 1321--1334. :doi:`10.1175/MWR-D-14-00269.1`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.MultivariateNormalTriL(event_shape=3)
    >>> p = {"loc": torch.zeros(4, 3), "scale_tril": torch.eye(3).expand(4, 3, 3)}
    >>> g = torch.Generator().manual_seed(0)
    >>> kleros.metrics.variogram_score(head, p, torch.zeros(4, 3), generator=g).shape
    torch.Size([4])
    """
    p, y = _check(head, p, y, "variogram_score")
    m = _check_count("variogram_score", "num_samples", num_samples, 1)
    if isinstance(order, bool) or not isinstance(order, int | float) or not order > 0:
        raise ValueError(f"kleros.metrics.variogram_score needs order > 0, got {order!r}")
    d = math.prod(head.event_shape)
    if d < 2:
        raise ValueError(
            "kleros.metrics.variogram_score compares the elements of a target vector, got "
            f"event_shape={head.event_shape} with {d} element per row. For scalar targets "
            "use head.crps or kleros.metrics.energy_score"
        )
    x, t = _sample_rows(head, p, y, "variogram_score", m, generator)
    i, j = torch.triu_indices(d, d, offset=1, device=t.device)
    observed = (t[:, i] - t[:, j]).abs() ** order
    expected = torch.zeros_like(observed)
    step = max(1, _CHUNK // max(1, observed.numel()))
    for c in torch.split(x, step):
        expected += ((c[..., i] - c[..., j]).abs() ** order).sum(0)
    score = ((observed - expected / m) ** 2).sum(-1)
    return score.reshape(y.shape[: y.ndim - len(head.event_shape)]).to(_dtype_of(p))


def reliability(
    head: DistributionHead,
    p: Params,
    y: Tensor,
    *,
    n_bins: int = 15,
    binning: str = "uniform",
    num_resamples: int = 100,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    r"""Compute the reliability diagram and the expected calibration error of a classifier.

    Groups the predictions by their predicted probability and compares, in each group,
    the mean probability with the observed frequency. A calibrated classifier lies on
    the diagonal. ``ece_reference`` is the error that a perfectly calibrated classifier
    would show on the same number of predictions: an ``ece`` near it is as good as this
    sample can tell.

    Read more in the :ref:`User Guide <metrics>`.

    Parameters
    ----------
    head : DistributionHead
        The head that returned ``p``: :class:`~kleros.layers.IndependentBernoulli`, or a
        head with class probabilities (``probs``):
        :class:`~kleros.layers.IndependentCategorical`,
        :class:`~kleros.layers.IndependentOrdinalLogistic`, the classification
        last-layer heads, or an :class:`~kleros.layers.EnsembleAverageDistribution` of
        one of them.
    p : dict of str to Tensor
        Distribution parameters returned by the head.
    y : Tensor of shape (*batch_shape, *event_shape)
        Observed labels.
    n_bins : int, default=15
        Number of bins.
    binning : {"uniform", "quantile"}, default="uniform"
        ``"uniform"``: bins of equal width on ``[0, 1]``. ``"quantile"``: bins with
        equal numbers of predictions, edges at the quantiles of the probabilities.
    num_resamples : int, default=100
        Draws of labels from the predicted probabilities for ``ece_reference``.
    generator : torch.Generator, default=None
        Source of those draws, on the device of ``p``. ``None`` uses the global
        generator.

    Returns
    -------
    dict of str to Tensor
        ``edges`` of shape ``(n_bins + 1,)``; ``confidence`` (the mean predicted
        probability), ``frequency`` (the observed frequency) and ``count`` of shape
        ``(n_bins,)``, NaN and 0 for an empty bin; ``ece`` and ``ece_reference``,
        scalars.

    Raises
    ------
    ValueError
        If the head is not a classifier, ``n_bins`` or ``num_resamples`` is not a
        positive int, ``binning`` is unknown, or the shapes do not match.

    See Also
    --------
    pit : Calibration of a distribution over values, not labels.

    Notes
    -----
    For :class:`~kleros.layers.IndependentBernoulli` the probability is
    :math:`P(y = 1)` and the frequency that of :math:`y = 1`. For heads with classes it
    is the top-label confidence, the largest class probability, and the frequency that
    of a correct prediction [1]_. Every element of every row is one prediction.

    With :math:`N` predictions and :math:`B_b` the predictions in bin :math:`b`,

    .. math::

        \text{ECE} = \sum_b \frac{|B_b|}{N} \left| \overline{\text{conf}}(B_b)
            - \overline{\text{freq}}(B_b) \right|.

    The binned estimate is biased upwards: with the default 15 equal-width bins, a
    perfectly calibrated classifier gets about 0.02 on 2,000 predictions and 0.01 on
    10,000 (design 0025).
    ``ece_reference`` measures that bias for the predictions at hand, by consistency
    resampling [2]_: it draws labels from the predicted probabilities, keeps the bins,
    and averages the ECE of the draws.

    References
    ----------
    .. [1] Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of
       modern neural networks. *Proceedings of the 34th International Conference on
       Machine Learning*, 1321--1330. :arxiv:`1706.04599`
    .. [2] Bröcker, J. and Smith, L. A. (2007). Increasing the reliability of
       reliability diagrams. *Weather and Forecasting*, 22(3), 651--661.
       :doi:`10.1175/WAF993.1`

    Examples
    --------
    >>> import torch
    >>> import kleros
    >>> head = kleros.layers.IndependentBernoulli()
    >>> g = torch.Generator().manual_seed(0)
    >>> probs = torch.rand(2000, generator=g)
    >>> y = (torch.rand(2000, generator=g) < probs).float()
    >>> p = {"logits": torch.logit(probs)}
    >>> r = kleros.metrics.reliability(head, p, y, n_bins=10, generator=g)
    >>> r["confidence"].shape, bool(r["ece"] < 3 * r["ece_reference"])
    (torch.Size([10]), True)
    """
    p, y = _check(head, p, y, "reliability")
    n_bins = _check_count("reliability", "n_bins", n_bins, 1)
    num_resamples = _check_count("reliability", "num_resamples", num_resamples, 1)
    if binning not in ("uniform", "quantile"):
        raise ValueError(
            'kleros.metrics.reliability needs binning="uniform" (equal widths) or '
            f'"quantile" (equal counts), got {binning!r}'
        )
    inner = _member(head)
    if isinstance(inner, IndependentBernoulli):
        conf = head.mean(p)
        outcome = y == 1
    elif callable(probs := getattr(head, "probs", None)):
        conf, label = probs(p).max(-1)
        outcome = label == y
    else:
        raise ValueError(
            "kleros.metrics.reliability needs a classifier: IndependentBernoulli or a head "
            f"with class probabilities (probs), got {type(head).__name__}. For a "
            "distribution over values use kleros.metrics.pit or kleros.metrics.coverage"
        )
    conf, outcome = conf.reshape(-1).double(), outcome.reshape(-1).double()
    n = conf.numel()
    if binning == "uniform":
        edges = torch.linspace(0, 1, n_bins + 1, dtype=conf.dtype, device=conf.device)
    else:
        levels = torch.linspace(0, 1, n_bins + 1, dtype=conf.dtype, device=conf.device)
        edges = torch.quantile(conf, levels)
    index = torch.bucketize(conf, edges[1:-1], right=True)

    def bin_sums(values: Tensor) -> Tensor:
        """Sum ``values`` (``[..., n]``) per bin, ``[..., n_bins]``."""
        out = values.new_zeros(values.shape[:-1] + (n_bins,))
        return out.index_add_(-1, index, values)

    count = bin_sums(torch.ones_like(conf))
    conf_sum, outcome_sum = bin_sums(conf), bin_sums(outcome)
    ece = (conf_sum - outcome_sum).abs().sum() / max(n, 1)
    total = conf.new_zeros(())
    step = max(1, _CHUNK // max(1, n))
    for start in range(0, num_resamples, step):
        r = min(step, num_resamples - start)
        draws = torch.rand(r, n, generator=generator, dtype=conf.dtype, device=conf.device)
        total += (conf_sum - bin_sums((draws < conf).to(conf.dtype))).abs().sum() / max(n, 1)
    dtype = _dtype_of(p)
    empty = count == 0
    nan = torch.full_like(count, math.nan)
    return {
        "edges": edges.to(dtype),
        "confidence": torch.where(empty, nan, conf_sum / count.clamp(min=1)).to(dtype),
        "frequency": torch.where(empty, nan, outcome_sum / count.clamp(min=1)).to(dtype),
        "count": count.long(),
        "ece": ece.to(dtype),
        "ece_reference": (total / num_resamples).to(dtype),
    }
