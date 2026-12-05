.. _tabm:

TabM: ensembles in one model
============================

A distribution head learns how noisy the data is (aleatoric uncertainty), but a single
network is as confident far from its training data as near it. An **ensemble** of
networks adds what the members disagree on (epistemic uncertainty): trained from
different starts, they agree where the data was dense and drift apart where it was not.
A plain deep ensemble costs ``k`` trainings and ``k`` models to serve. TabM [1]_ packs
the ``k`` MLPs of a tabular ensemble into one module whose members share most of their
weights: they train together, in one forward pass, and the sharing regularises them. On
tabular benchmarks TabM is among the most accurate deep models [1]_.

.. code-block:: python

    head = kleros.layers.IndependentNormal(event_shape=1)
    head.estimate_target_stats_(y_train)
    backbone = kleros.layers.TabMBackbone(in_features=8)        # k = 32 members
    proj = kleros.layers.LinearEnsemble(
        in_features=backbone.hidden_size, out_features=head.input_size, ensemble_size=32
    )
    model = nn.Sequential(backbone, proj, head)   # [B, 8] -> params [B, 32, 1]

    loss_fn = kleros.losses.NLLLoss(head)
    y_k = y[:, None].expand(-1, 32, -1)   # [B, 32, 1]: the target of each member
    loss = loss_fn(model(x), y_k)          # the mean of the 32 member losses

:class:`~kleros.layers.TabMBackbone` returns one feature vector per member,
``[B, k, hidden_size]``; :class:`~kleros.layers.LinearEnsemble` is the output layer of
each member, and the head sees the member dim as one more batch dim. Every head works,
and the model exports to ONNX and ``.pt2`` like any other. Behind
:ref:`numerical embeddings <numerical-embeddings>`, pass ``nn.Flatten(-2)`` and
``feature_sizes=embedding_dim``:

.. code-block:: python

    embeddings = kleros.layers.PiecewiseLinearEmbeddings(
        num_features=8, embedding_dim=12
    )
    backbone = kleros.layers.TabMBackbone(in_features=8 * 12, feature_sizes=12)
    model = nn.Sequential(embeddings, nn.Flatten(-2), backbone, proj, head)

When to use it
--------------

Use it as the backbone of tabular models, numerical columns (embedded or not) and
encoded categorical columns, whenever a plain MLP would do: it is usually more accurate,
and it gives an epistemic uncertainty for free. It is not for images or sequences, whose
backbones are not MLPs.

.. figure:: ../auto_examples/images/sphx_glr_plot_tabm_001.png
   :target: ../auto_examples/plot_tabm.html
   :align: center

In :ref:`sphx_glr_auto_examples_plot_tabm.py`, the training data of a regression has a
gap. On the test rows, an MLP and TabM reach a test NLL of 0.26 and 0.23. In the gap,
the MLP's 90% intervals cover 58% of the rows (NLL 1.26); TabM's cover 90% (NLL −0.01),
and its members disagree 2.5 times more there than on the test rows.

Train the members, not the ensemble
-----------------------------------

.. important::

   The loss is the **mean of the members' losses**, each member on its own prediction.
   Never train on the loss of the ensemble's prediction (the averaged probabilities, the
   mixture density or the averaged mean).

Why: the ensemble's prediction is a combination of the members, so its loss rewards
members that make up for each other. Each one stops fitting the data on its own: one
predicts too high where another predicts too low, and they spread apart even on the
training rows. Their disagreement then no longer says where the model lacks data, which
is the point of the ensemble. In the example above, TabM trained on the loss of the
mixture has members that disagree *more* on the test rows than in the gap (epistemic
standard deviation 0.19 against 0.16, where the right training gives 0.03 against 0.07),
and its 90% intervals cover 85% of the test rows and 75% of the gap.

With Kleros, the right loss is the default: give the head's params ``[B, k, ...]`` and
the target expanded to the same shape to :class:`~kleros.losses.NLLLoss` with
``reduction="mean"``, which averages over rows and members. A ``weight`` or a ``mask``
is expanded the same way.

.. code-block:: python

    params = model(x)                                 # [B, k, 1]
    y_k = y[:, None].expand(-1, k, *y.shape[1:])      # [B, k, 1]: each member's target
    loss = loss_fn(params, y_k)                       # right: mean of member losses

    # WRONG: the loss of the ensemble's prediction
    log_p = head.log_prob(params, y_k)[..., 0]        # [B, k]
    loss = -(log_p.logsumexp(1) - math.log(k)).mean()

What *is* computed on the ensemble is the evaluation: early stopping and model selection
look at the ensemble's validation score, here the NLL of the mixture, the second formula
above on validation rows.

One batch per member
--------------------

By default every member sees the same rows at each step. In the main experiments of TabM
[1]_, each member has its own batch, as the networks of a real deep ensemble have their
own order of the data; this makes the members more different. With
``per_member_batches=True`` the backbone takes ``[B, k, in_features]`` in training mode,
row ``i`` of dim −2 for member ``i``, and ``[B, in_features]`` in eval mode, so
validation and serving are unchanged. The batches are one permutation of the rows per
member:

.. code-block:: python

    n = len(x_train)
    perm = torch.stack([torch.randperm(n) for _ in range(k)], dim=1)   # [N, k]
    for idx in perm.split(256):                         # idx [B, k]
        loss = loss_fn(model(x_train[idx]), y_train[idx])   # x [B, k, in], y [B, k, 1]

Use ``nn.Flatten(-2)`` after embeddings, which flattens ``[B, k, F, d]`` to
``[B, k, F·d]`` here and ``[B, F, d]`` to ``[B, F·d]`` in eval mode.

The ensemble's prediction
-------------------------

The exported model returns one distribution per member: its summaries are
``[B, k, ...]``. The prediction is their mixture
:math:`p(y \mid x) = \frac1k \sum_i p_i(y \mid x)`, whose mean and variance are

.. math::

    \mathbb E[y] = \frac1k \sum_i \mu_i, \qquad
    \operatorname{Var}[y] = \underbrace{\frac1k \sum_i \sigma_i^2}_{\text{aleatoric}}
    + \underbrace{\frac1k \sum_i (\mu_i - \mathbb E[y])^2}_{\text{epistemic}},

with :math:`\mu_i` and :math:`\sigma_i` the mean and standard deviation of member
:math:`i`. Its quantiles are not the mean of the members' quantiles: they solve
:math:`\frac1k \sum_i F_i(q) = \alpha`. For classification, average the probabilities,
not the logits.

Fewer members for serving
-------------------------

Serving cost grows with ``k``. After training, :func:`~kleros.layers.select_members_`
keeps a subset of the members, in every ensemble module of the model at once, so that
each member keeps its own output layer. Choose the members on held-out validation rows,
never on the training rows, where the members that overfit look best and all members
agree more than on new data. A greedy choice, adding at each step the member that lowers
the ensemble's validation NLL the most, works well; the gallery keeps 8 of 32 members at
no loss. Pruning is optional: a model that is not pruned serves the full ensemble, at
``k`` times the cost of one member. Training with ``k=32`` and keeping 8 members gives a
better model than training with ``k=8`` [1]_.

The math
--------

With ``sharing="batch"`` (TabM), block :math:`l` of member :math:`i` is a BatchEnsemble
layer [2]_:

.. math::

    h_l = \phi\big(s_{l,i} \odot (W_l (r_{l,i} \odot h_{l-1})) + b_{l,i}\big),

a linear layer of weight :math:`W_l \circ (s_{l,i} r_{l,i}^\top)`: the members share
:math:`W_l` and own the vectors :math:`r_{l,i}`, :math:`s_{l,i}`, :math:`b_{l,i}`. At
the start, :math:`r_{1,i}` is random, one draw per member and feature (``feature_sizes``
groups the columns of one feature), and everything else is equal across members, so the
members differ only in how they scale the input. With ``sharing="mini"`` (TabM-mini),
member :math:`i` is one shared MLP applied to :math:`r_i \odot x`: lighter and faster,
and sometimes better because it regularises more. The order matters: the members must
differ before the first layer mixes the features, which both variants do.

The defaults are those of the authors: ``ensemble_size=32``, ``num_layers=3``,
``hidden_size=512``, ``dropout=0.1``, ReLU. ``activation`` also accepts
``"leaky_relu"``, ``"gelu"`` and ``"silu"`` for experiments; TabM was only evaluated
with ReLU.

Costs and limits
----------------

- **Compute**: every layer processes ``k`` rows per input row, so training and serving
  cost about ``k`` times one MLP of the same width; the sharing saves weights and
  memory, not compute. :func:`~kleros.layers.select_members_` lowers the serving cost.
- **Weights**: ``"batch"`` adds three vectors per member and layer to one MLP,
  ``"mini"`` one vector per member.
- **Summaries are per member** in an exported model; combining them into the mixture's
  mean, standard deviation or quantiles is up to the caller.
- **Not provided**: a last-layer head shared by the members, and sparse GP heads on
  TabM, whose distance-awareness would need a spectrally normalised TabM.

References
----------

.. [1] Y. Gorishniy, A. Kotelnikov and A. Babenko, "TabM: Advancing tabular deep
   learning with parameter-efficient ensembling", ICLR 2025. :arxiv:`2410.24210`
.. [2] Y. Wen, D. Tran and J. Ba, "BatchEnsemble: an alternative approach to efficient
   ensemble and lifelong learning", ICLR 2020. :arxiv:`2002.06715`
