torch-kleros
============

Probabilistic layers for PyTorch. A **distribution head** maps the output of a network to
the distribution parameters of the conditional distribution ``p(y | x)``. It trains with the
negative log likelihood and exports to a deterministic ONNX graph that serves means,
standard deviations, quantiles and samples.

.. code-block:: python

    import torch.nn as nn
    import kleros

    head = kleros.layers.IndependentNormal(event_shape=1).fit_target_stats_(y_train)
    proj = nn.Linear(64, head.input_size)
    model = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), proj, head)

    loss = kleros.losses.NLLLoss(head)(model(x), y)
    kleros.serving.export_onnx(model, x[:8], "model.onnx", quantiles=(0.1, 0.5, 0.9))

.. toctree::
   :maxdepth: 2

   user_guide/index
   auto_examples/index
   api/index
   glossary
