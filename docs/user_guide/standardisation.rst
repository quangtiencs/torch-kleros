.. _standardisation:

Standardisation
===============

Networks train best when their outputs are of order one. Targets in original units can be
anything: prices around 250000, concentrations around 1e-6. A head therefore predicts in
:term:`standardised units` and converts to :term:`original units` itself. You never
standardise ``y`` by hand: every head method takes and returns original units.

Each head with a ``location`` or ``scale`` distribution parameter owns float32 buffers of
shape ``event_shape``. The roles decide which:

======================================  ===================================  =================================
Kind                                    Buffers                              ``estimate_target_stats_(y)`` sets
======================================  ===================================  =================================
affine (a ``location`` role)            ``target_loc``, ``target_scale``     mean and standard deviation
scale-only (a ``scale`` role only)      ``target_scale``                     mean of ``y``
none (no role, e.g. Bernoulli)          none                                 raises ``TypeError``
======================================  ===================================  =================================

Scale-only heads model positive targets and counts, whose support a shift would leave. They
use the mean, which is defined for data with zeros and for constant data. Set the statistics
from training data:

.. code-block:: python

    head = kleros.layers.IndependentNormal(event_shape=3).estimate_target_stats_(y_train, mask=mask)

:meth:`~kleros.layers.DistributionHead.estimate_target_stats_` computes the population mean and
standard deviation per element in float64, ignoring masked entries and NaNs. Heads with their
own target transform apply it first: the log-normal head computes the statistics of
``log y``. You can also pass ``target_loc=`` and ``target_scale=`` to the constructor.

How each role is transformed
----------------------------

======================  ====================================
Role                    Original units
======================  ====================================
``"location"``          ``target_loc + target_scale * v``
``"scale"``             ``target_scale * v``
none (unitless)         ``v``, unchanged
======================  ====================================

The NLL in original units equals the standardised NLL plus ``sum(log target_scale)`` over
observed elements, plus the log-Jacobian of the head's own transform (``sum(log y)`` for the
log-normal head). Gradients are the same up to rounding.

Limits
------

Float32 resolves ``|target_loc| * 2**-24`` in original units, 0.0156 at 250000. When
``|target_loc| / target_scale > 1e4``, use float64 inputs, or export with
``include_params=True`` and post-process the distribution parameters in float64.

Do not call ``model.half()``: fp16 overflows above 65504 and bf16 keeps about three
significant digits, so heads refuse half-precision buffers. Use :class:`torch.autocast`;
heads switch it off for their own computations and return float32.
