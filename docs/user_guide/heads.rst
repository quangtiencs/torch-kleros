.. _heads:

Distribution heads
==================

A point regression predicts one number per target. A **distribution head** predicts a whole
conditional distribution ``p(y | x)``: its location, its spread and, depending on the
family, its tails or modes. From that distribution you get intervals, quantiles, samples and
a likelihood to compare models with.

A head is the last layer of a network. The layer before it, ``proj``, produces the
:term:`raw` output; the head turns it into :term:`distribution parameters` in
:term:`original units`:

.. code-block:: python

    import torch.nn as nn
    import kleros

    head = kleros.layers.IndependentNormal(event_shape=1).fit_target_stats_(y_train)
    proj = nn.Linear(64, head.input_size)
    model = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), proj, head)

    params = model(x)                       # {"loc": [B, 1], "scale": [B, 1]}
    head.quantiles(params, (0.1, 0.5, 0.9))  # [B, 1, 3]

In statistical terms a head is a generalised linear model on top of the network: ``raw`` is
the linear predictor, each constraint is an inverse link function, and the head class is the
family.

Choosing a head
---------------

============================================  =========================================================
Target                                        Head
============================================  =========================================================
real, light tails                             :class:`~kleros.layers.IndependentNormal`
real, with outliers                           :class:`~kleros.layers.IndependentLaplace`
============================================  =========================================================

Every head treats the elements of a target vector as independent (the ``Independent``
prefix). Shapes are exact: ``y`` must have shape ``[B..., *event_shape]``, and nothing is
broadcast implicitly.

.. _heads-normal:

Normal
------

:class:`~kleros.layers.IndependentNormal` has ``loc`` and ``scale`` per element. Its NLL is
a squared error weighted by the learned noise level, plus ``log scale``. It is the right
first choice for real targets whose errors have light tails. Quantiles are closed form.

.. _heads-laplace:

Laplace
-------

:class:`~kleros.layers.IndependentLaplace` has exponential tails. Its NLL grows linearly in
the error, so ``loc`` estimates the conditional median, as an absolute-error regression
does. Quantiles are closed form and the cdf is exact in float32.
