.. _training:

Training
========

Train a head with :class:`kleros.losses.NLLLoss`, the negative log likelihood of the targets
under the predicted distribution (:class:`~kleros.layers.IndependentSplineQuantile` trains
with :class:`kleros.losses.CRPSLoss` instead, see :ref:`training-crps`):

.. code-block:: python

    loss_fn = kleros.losses.NLLLoss(head)
    for x, y in loader:
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()

Missing targets and weights
---------------------------

Pass ``mask`` (bool, ``True`` = observed) per sample, shape ``[B...]``, or per element,
shape ``[B..., *event_shape]``. Masked targets may be NaN: the loss replaces them with an
in-support value and removes their terms with ``torch.where``, so neither the loss nor the
gradients see a NaN. ``weight`` takes the same two shapes.

``reduction="mean"`` divides the weighted sum by the number of samples, even with weights,
so the loss scale does not depend on how many targets are observed. This differs from the
weighted mean of :class:`torch.nn.CrossEntropyLoss`.

With ``validate=True`` (the default) the loss checks eagerly that observed targets lie
in the head's support and names the bad positions. On its first call it also warns when
the targets are far from order one in standardised units, usually because
:meth:`~kleros.layers.DistributionHead.estimate_target_stats_` was not called (see
:ref:`standardisation-skipped`).

These two checks are the only training code that reads tensor values on the host. Such a
read waits for the device to finish (a sync), and it breaks
``torch.compile(fullgraph=True)``, so head methods never do it. The checks are a
deliberate exception, because a wrong target is cheaper to report where it enters than
to debug as a ``NaN`` later: the support check costs one sync per call and the scale
check one sync per loss. Pass ``validate=False`` under :func:`torch.compile` or when
every millisecond counts; the head methods then contain no Python branch on tensor
values.

.. _training-crps:

Training with the CRPS
----------------------

The likelihood judges a prediction by the density at the target. The continuous ranked
probability score (CRPS) judges it by the whole cdf:

.. math::

    \mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty}
        \bigl(F(x) - \mathbf{1}\{x \ge y\}\bigr)^2 \, dx .

It is zero for a point prediction on the target, grows with the distance of the predicted
mass from it, and is the absolute error when the prediction is a single point. Like the
likelihood it is a proper scoring rule [1]_: on average it is smallest for the true
distribution. It is in the units of the target.

:class:`kleros.losses.CRPSLoss` is used exactly as ``NLLLoss``, with the same masks,
weights, reductions and checks:

.. code-block:: python

    head = kleros.layers.IndependentSplineQuantile(event_shape=1)
    loss_fn = kleros.losses.CRPSLoss(head)
    loss = loss_fn(model(x), y)

**When to use it.** It is the loss of :class:`~kleros.layers.IndependentSplineQuantile`,
whose step density maximum likelihood cannot fit (:ref:`heads-spline-quantile`). It needs
a head with a closed-form score, ``head.has_crps``; for any other head the loss raises
``NotImplementedError`` and names the loss that trains it.

**Units.** Because the score has the units of the target, a sum over target elements in
original units would be dominated by the element with the largest unit. The loss therefore
divides the score of each element by the head's ``target_scale``;
:meth:`~kleros.layers.DistributionHead.crps` itself returns original units, for
reporting. With :term:`per-row statistics` the loss does not see the scale of a row:
pass ``weight=1 / target_scale`` of each row.

**Limits.** The gradient of the score in the target is bounded by 1, so one distant target
moves the fit less than under the likelihood. The price is that the score is less
sensitive to the far tails: a tail that is too light costs little.

Initialising the head
---------------------

A good starting point speeds up training and avoids early divergence.
:meth:`~kleros.layers.DistributionHead.init_bias_` sets the bias of ``proj`` so that the
head starts at given values, in original units:

.. code-block:: python

    head.init_bias_(proj, loc=y_train.mean(), scale=y_train.std())
    head.init_bias_(proj, zero_weight=True, loc=torch.tensor([-1.0, 0.0, 1.0]))  # mixtures

``zero_weight=True`` also zeroes the matching rows of ``proj.weight``, so the start is
exact for every input. For mixtures it then needs component values that differ, because
identical components receive identical gradients and never separate. Logits also accept
probabilities through their probs alias: ``probs=`` for ``logits``.

References
----------

.. [1] Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction,
   and estimation. Journal of the American Statistical Association 102(477), 359-378.
   :doi:`10.1198/016214506000001437`
