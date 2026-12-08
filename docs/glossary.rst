Glossary
========

These words have one meaning everywhere in the code and the documentation (``SPEC.md`` §2).

.. glossary::

   head
      A module that maps the network output to the parameters of the conditional
      distribution ``p(y | x)``. Its ``forward`` returns :term:`params`. Base class:
      :class:`kleros.layers.DistributionHead`.

   raw
      The unconstrained input of a head, ``[B..., input_size]``. Usually the output of an
      ``nn.Linear`` named ``proj``.

   params
   distribution parameters
      The plain ``dict[str, Tensor]`` returned by a head, constrained and in
      :term:`original units`. Not the network weights returned by ``model.parameters()``.

   batch shape
      All dims of the head's input except the last, written ``B...``.

   event shape
      The shape of one target. ``event_shape=()`` means one scalar target per sample.

   original units
      The units of ``y``. Everything a user passes in or gets back is in original units.

   standardised units
      ``(y - target_loc) / target_scale``: what the network predicts internally.

   per-row statistics
      ``target_loc`` and ``target_scale`` passed to the head's ``forward`` for each row,
      of shape ``(*batch_shape, *event_shape)``, in place of the head's buffers: an
      exposure, a baseline prediction, the scale of a row's own history. Computed only
      from what is known when predicting, never from the row's own target. See
      :ref:`per-row-stats`.

   summary
      A served quantity: ``mean``, ``stddev``, ``p50``, ...

   bound distribution
      ``head.bind(params)``: a plain Python view pairing a head with params, so its methods
      need no ``params`` argument.

   noise
      Standard random draws that do not depend on params; ``transform_noise`` maps them to
      samples.

   Bayesian module
      A module with a posterior over its weights. It returns a plain tensor (or params, if
      it is also a head) and has ``kl()``.

   last-layer head
      A head that owns the last layer of the network and a posterior over its weights: a
      head and a Bayesian module at once. Its input is the features, not raw, and it
      integrates over its posterior in closed form instead of sampling.

   numerical embedding
      A layer that maps numerical features ``(*batch_shape, num_features)`` to one vector
      per feature, ``(*batch_shape, num_features, embedding_dim)``, before the backbone
      mixes the features. Deterministic. See :ref:`numerical-embeddings`.

   random features
      The output of a layer that applies fixed random projections and a nonlinearity,
      ``(*batch_shape, in_features)`` to ``(*batch_shape, out_features)``, such that the
      inner product of two outputs estimates a kernel of the two inputs. The projections
      are never trained. Deterministic once drawn. See :ref:`random-features`.

   ensemble member
      One of the ``k`` networks of an ensemble module, such as
      :class:`~kleros.layers.TabMBackbone`. The member dim is dim −2,
      ``(*batch_shape, k, features)``; a head on top treats it as one more batch dim, so
      its distribution parameters are ``(*batch_shape, k, ...)``. See :ref:`tabm`.

   bin edges
      The quantiles of each training feature that split its range into the bins of a
      piecewise-linear embedding: set by ``estimate_bins_`` and saved in the
      ``state_dict``.
