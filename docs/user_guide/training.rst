.. _training:

Training
========

Train a head with :class:`kleros.losses.NLLLoss`, the negative log likelihood of the targets
under the predicted distribution:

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
