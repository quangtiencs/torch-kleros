.. _serving:

Serving with ONNX
=================

:func:`kleros.serving.export_onnx` exports a model that ends in a head to an ONNX graph
that computes the served quantities directly:

.. code-block:: python

    kleros.serving.export_onnx(
        model, x[:8], "model.onnx",
        summaries=("mean", "stddev"), quantiles=(0.05, 0.5, 0.95), noise_input=True,
    )
    # outputs "mean", "stddev", "p5", "p50", "p95", "sample"

The model is exported in ``eval()`` mode under ``torch.no_grad()``, and its previous modes
are restored. Dim 0 of every input is dynamic; each example input needs a batch size of at
least 2, because :func:`torch.export.export` specialises size-1 dims.

Outputs
-------

``summaries`` takes ``"mean"`` and ``"stddev"`` where they exist (``head.supported_summaries()``).
Each quantile level becomes one output named ``"p"`` plus the level in percent, with ``_`` as
decimal point and no exponent: 0.5 gives ``p50``, 0.025 gives ``p2_5``, 1e-7 gives
``p0_00001``. ``include_params=True`` adds ``"params.<name>"`` outputs.
With ``noise_input=True`` the graph takes noise drawn by the caller, shape
``[S, B..., *event_shape]`` with a dynamic ``S``, and returns ``"sample"``.

Metadata
--------

The ONNX metadata key ``"kleros"`` holds JSON with the Kleros, torch and opset versions, the
head's class and constructor arguments, and the names and shapes of every input and output,
with each quantile's exact float level. Read it with ``onnx.load(path).metadata_props``.

.. figure:: /auto_examples/images/sphx_glr_plot_onnx_export_001.png
   :target: ../auto_examples/plot_onnx_export.html
   :align: center

   Interval, mean and samples served by onnxruntime
   (:ref:`sphx_glr_auto_examples_plot_onnx_export.py`).
