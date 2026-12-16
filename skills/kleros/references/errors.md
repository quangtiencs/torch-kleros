# Errors and their fixes

Every kleros error says what was expected, what was received and the fix. The common ones:

| Message starts with | Cause | Fix |
|---|---|---|
| `IndependentNormal(event_shape=1) expects 2 input features ... got 64` | The projection does not match the head. | `nn.Linear(n, head.input_size)`, or without an instance `kleros.layers.IndependentNormal.params_size(event_shape=1)`. |
| `IndependentNormal.log_prob expects y of shape [B..., *event_shape] = [3, 1], got [3]` | `y` lacks the event dims. | `y.unsqueeze(-1)`, or build the head with `event_shape=()`. |
| `__init__() takes 1 positional argument but 2 were given` | Positional constructor argument. | Keywords only: `IndependentNormal(event_shape=1)`. |
| `... methods take params, the plain dict returned by head(raw) ...; got Independent` | A `torch.distributions` object was passed. | Pass the dict from `model(x)`; use `head.to_torch(params)` only for other code. |
| `mask must be a bool tensor (True = observed)` | Float or int mask. | `mask = ~torch.isnan(y)` or `mask.bool()`. |
| `NLLLoss found observed targets outside the support of ...` | Targets out of range: negative for positive heads, not whole numbers for counts, 0 or 1 for Beta, shares not summing to 1. | Fix `y`, or mask those entries. |
| `__init__() got an unexpected keyword argument 'target_loc'` | `target_loc=` given to a scale-only head (positive or count targets), or statistics given to a head without roles. | Remove the argument: see "Standardisation" in the catalog. |
| `... has no location or scale role, so it has no target stats` | `estimate_target_stats_` on Beta, Bernoulli, Categorical, Dirichlet or von Mises. | Do not call it. |
| `... is scale-only, so its target_scale is the mean of y, which keeps the standardised mean at 1; robust=True applies to heads with a location role` | `robust=True` on a count or positive head. | Remove `robust=True`, or pass `target_scale=`. |
| `estimate_target_stats_ needs at least 2 observed values per element` | Too few training targets. | Pass `target_loc=` and `target_scale=` to the constructor. |
| `estimate_target_stats_ found an element with zero spread` | A constant target element. | Pass `target_scale=` to the constructor. |
| `... is scale-only (...), so forward takes target_scale but no target_loc` | A per-row `target_loc` on a count or positive head. | Pass `target_scale` only; fold an offset into it. |
| `... has no distribution parameter with a location or scale role, so forward takes no target_scale` | Per-row statistics on Beta, Bernoulli, Categorical, Dirichlet or von Mises. | Remove them. |
| `....forward expects target_scale of shape [B..., *event_shape] = [3, 1], one value per row, got [3]` | A per-row statistic without the event dims. | `target_scale.reshape(3, 1)`, matching `raw`'s batch and the event shape. |
| `IndependentNormal.forward takes target_scale as a Tensor of shape [B..., *event_shape], got float` | A number for every row. | Pass `target_scale=` to the constructor, or a tensor per row. |
| `... does not support the summary 'stddev'; supported: [...]` | The moment does not exist (Cauchy, Student-t with small `df`, von Mises, categorical). | Use quantiles, or a summary from the list. |
| `... has no rsample` | The head is not reparameterisable (mixtures, counts, gated heads, von Mises). | Use `sample`, or a score-function estimator. |
| `... is a joint head, so weight must be constant within a vector` | Per-element weights on a joint head. | One weight per sample or per vector. |
| `found target buffers of dtype torch.float16` | `.half()` on a model with a head. | Keep the head in float32 and use `torch.autocast`. |
| `export_onnx needs onnx and onnxscript; install the [export] extra` | Missing extra. | `pip install "torch-kleros[export]"`. |
| `with dynamic_batch=True every example input needs batch size >= 2` | Example input of batch 1. | Export with a batch of 2 or more; any batch works at run time. |
| `the model must end in the head and return its distribution parameters` | A module after the head, or a model returning something else. | Make the head the last module. |
| `find_head found ... in the model; pass head= explicitly` | No head, or several outermost heads. | `export_onnx(..., head=head)`. |
| `the model takes 2 inputs, so pass input_names=(...)` | Several model inputs. | `input_names=("a", "b")`. |
| `inductor_configs only applies with aoti=True` | `inductor_configs=` passed to a plain `.pt2` export. | Add `aoti=True`, or drop `inductor_configs`. |
| `... has no kleros metadata; write it with kleros.serving.export_pt2` | `load_pt2` on a `.pt2` saved by `torch.export.save` directly. | Export with `kleros.serving.export_pt2`. |
| `the program takes the inputs ['x'], got ['y']` | Wrong input names for a `ServedProgram`. | Use the names in `program.input_names`. |
| `ELBOLoss found no Bayesian module in ...; use kleros.losses.NLLLoss` | `ELBOLoss` on a model without Bayesian layers. | Use `NLLLoss`, or replace `proj` by `kleros.layers.BayesianLinear`. |
| `mc_predict found no Bayesian module in ...` | `mc_predict` on a deterministic model. | Add a Bayesian layer, or call the model once. |
| `... is a Bayesian module: train it with kleros.losses.ELBOLoss(head, model, num_train=N)` | `NLLLoss` on a last-layer head (`Variational*`). | `kleros.losses.ELBOLoss(head, model, num_train=len(y_train))`. |
| `mc_predict found only last-layer heads (...)` | `mc_predict` on a model whose only Bayesian module is a last-layer head. | Call the model once: the head integrates over its posterior. |
| `... owns its last layer, so there is no proj to initialise` | `init_bias_` on a last-layer head. | `head.estimate_target_stats_(y_train)`, or pass `target_loc=` and `target_scale=`. |
| `... fixes its noise shape from num_train=... and kl_weight=..., but ELBOLoss got` | `VariationalRegressionStudentT` built for another training size than its `ELBOLoss`. | Pass the same `num_train` and `kl_weight` to both. |
| `... does not support the summary 'feature_log_density'; ...; call head.estimate_feature_density_` | The generative head's density before it is fitted. | `head.estimate_feature_density_([(backbone(x_train), y_train)])` under `torch.no_grad()`, then predict in `eval` mode. |
| `SpectralConv2d(input_size=...) bounds the operator norm on inputs of spatial size ...; build the layer with input_size=` | An input whose height or width differs from the `input_size` the convolution was built for. | Build it with `input_size=` the spatial size it receives (the error names it). |
| `... needs a finite coeff > 0, the bound on its Lipschitz constant` | A spectral layer without a positive, finite `coeff`. | `coeff=0.95` in residual blocks, `coeff=3.0` in deep convolutional networks. |
| `... has no bin edges yet; call estimate_bins_(x_train)` | A piecewise-linear embedding or encoding used, or exported, before its bins exist. | `layer.estimate_bins_(x_train)` on the numerical training features, or `load_state_dict` of a trained layer. |
| `PeriodicEmbeddings(num_features=3) expects x of shape [B..., num_features] = [B..., 3]` | The input does not have one column per feature the layer was built for (also the other embeddings). | Build the layer with `num_features=` the number of numerical columns, or pass only those columns. |
| `PeriodicEmbeddings(lite=True) shares its linear layer between features and needs activation=True` | `lite=True` with `activation=False`. | `activation=True`, or `lite=False`. |
| `RandomFourierFeatures(...) has no lengthscale yet; call estimate_lengthscale_(features)` | Random Fourier features used, or exported, before a lengthscale exists. | `layer.estimate_lengthscale_(backbone(x_train))` on the inputs of the layer, `lengthscale=` in the constructor, or `load_state_dict` of a trained layer. |
| `... takes kernel="rbf" (smooth functions), "matern52" (twice differentiable) or "matern32" (once differentiable, kinks), got` | A `kernel=` other than the three names, for `RandomFourierFeatures` or a `SparseGP*` head. | One of the three strings, lower case, as written. |
| `RandomFourierFeatures needs an even int out_features >= 2, a cosine and a sine per frequency` | An odd or non-positive `out_features`. | The next even number, which the message names. |
| `TabMBackbone(...) with per_member_batches=True in training mode expects x of shape [B..., ensemble_size, in_features]` | One batch for all members, `[B, in_features]`, while the backbone trains with one batch per member. | Index with `idx` of shape `[B, k]` (`x_train[idx]`), or call `model.eval()` to give every member the same rows. |
| `LinearEnsemble(ensemble_size=...) expects x of shape [B..., ensemble_size, in_features]` | The output layer gets features of another ensemble size or width. | Build it with the backbone's `ensemble_size` and `in_features=backbone.hidden_size`. |
| `select_members_ needs every ensemble module of the model to have the same ensemble_size` | The backbone and the output layer were built with different `ensemble_size`. | Build every ensemble module with one `ensemble_size`. |
| `EnsembleAverageDistribution is for evaluation and serving: train each member on its own loss` | `NLLLoss`, `CRPSLoss` or `ELBOLoss` given the average of an ensemble. | `kleros.losses.NLLLoss(head.member)(params, head.member_target(y))`; evaluate with `head.nll(params, y)`. |
| `EnsembleAverageDistribution supports the members ...; got` | A member head outside the supported families, or a last-layer head. | One of the heads the message lists; `Variational*` and `SparseGP*` heads have their own `epistemic_stddev`. |
| `MatryoshkaLinear needs nested_sizes as strictly increasing positive ints that end at in_features=` | Sizes out of order, repeated, or not ending at the width of the input. | Sizes such as `(2, 4, 8, 16)` for `in_features=16`, as the message suggests. |
| `MatryoshkaLinear(in_features=..., nested_sizes=...) expects x of shape [B..., ...], got` | The input is not as wide as `in_features` (or, after `select_size_(m)`, `m`). | Feed the vector the layer was trained on, or its stored prefix of the selected size. |
| `MatryoshkaLinear(...) already serves size` | `select_size_` with a second size: the weights of the other sizes were dropped. | Call `select_size_` on a copy (`copy.deepcopy`) for each size to serve. |
| `EnsembleAverageDistribution(...) expects raw of shape [B..., ensemble_size, input_size]` | The layer before the head is not a `LinearEnsemble` of the same `ensemble_size`. | `LinearEnsemble(in_features=..., out_features=head.input_size, ensemble_size=head.ensemble_size)`. |
| `EnsembleAverageDistribution(...) takes the member's params with the member dim last in the batch shape` | Params of one member, or of an ensemble of another size. | Pass `model(x)` of the model that ends in the head, `[B, k, ...]`. |
| `EnsembleAverageDistribution.member_target expects y of shape [B..., *event_shape]` | `y` without its event dims. | `y.unsqueeze(-1)`; with `per_member_batches=True` pass `y[idx]` to the loss as it is. |
| `SparseGPRegressionNormal.init_inducing_ draws num_inducing=... rows without replacement, got` | Fewer feature rows than inducing points. | Pass more training features, or a smaller `num_inducing=`. |
| `...init_inducing_ sets the lengthscale from distances between rows and needs at least 2 rows, got 1` | One feature row for a head with `num_inducing=1`. | Pass more training features. |
| `... fit_posterior_ takes batches of (features, y) or (features, y, mask)` | A single pair passed without a list, or extra entries such as weights or per-row statistics. | `head.fit_posterior_([(features, y)])`; weights and per-row statistics are not supported. |
| `... fit_posterior_ found a posterior narrower than the head can store` | Very many rows with a tiny noise level: a conditional posterior standard deviation (a diagonal entry of the Cholesky factor of the covariance) falls below 2e-6 times the prior's. | A smaller `prior_scale=` on the head, or a larger `kl_weight=`. |
| `... fit_posterior_ expects class indices 0, ... in y, got` | A label outside the classes, a fractional label, or a placeholder such as `-1` on an entry that is not masked. | Pass integer labels in `range(num_categories)`, and `mask` with `False` where the label is missing. |
| `SparseGPClassificationCategorical.fit_posterior_ needs expected_nll="jensen"` | The head was built with `expected_nll="delta"`, which is not a bound. | Train `q(u)` with `ELBOLoss` and Adam, or build the head with `expected_nll="jensen"`. |
| `SparseGPClassificationCategorical.estimate_ood_reference_ ranks feature_log_density, which is not fitted yet` | `estimate_ood_reference_` before `estimate_feature_density_`. | `head.estimate_feature_density_([(features, labels)])` on the training features, then `estimate_ood_reference_` on validation features. |
| `... has a piecewise-constant density, which maximum likelihood does not train ...; train it with kleros.losses.CRPSLoss(head)` | `NLLLoss` or `ELBOLoss` on `IndependentSplineQuantile`. | `kleros.losses.CRPSLoss(head)`; it takes the same `weight` and `mask`. |
| `CRPSLoss needs a head with a closed-form CRPS (head.has_crps), and ... has none; train it with kleros.losses.NLLLoss(head)` | `CRPSLoss` on a head without a closed-form score (the catalog says CRPS no). | `kleros.losses.NLLLoss(head)`, or `ELBOLoss` for a last-layer head, as the message says. |
| `... has no closed-form CRPS in kleros (head.has_crps is False). Estimate it from samples` | `head.crps` on a head whose score kleros does not compute in closed form. | `z = head.sample(params, (2, n))`, then `(z[0] - y).abs().mean(0) - (z[0] - z[1]).abs().mean(0) / 2`, valid only for a distribution with a finite mean (not a Student's t with `df <= 1`). |
| `the CRPS of IndependentStudentT is infinite for df <= 1/2, got df=...; use df > 1/2, or train with kleros.losses.NLLLoss(head)` | `head.crps` or `CRPSLoss` with `IndependentStudentT(df=0.5)` or less. | A larger `df` (4 is a robust default), or `NLLLoss`. |
| `the CRPS of IndependentSkewStudentT needs df > 1, where the mean exists; got df=.... Use df > 1, or train with kleros.losses.NLLLoss(head)` | `head.crps` or `CRPSLoss` with `IndependentSkewStudentT(df=1.0)` or less. | A larger `df`, or `NLLLoss`. |
| `... has no closed-form ... in kleros (... is False). Estimate it from samples` | `entropy` on a head without `has_entropy`, or `expected_excess`, `upper_cvar`, `lower_cvar` on one without `has_cvar` (the catalog's columns). | Use the estimate the message gives, from `head.sample(params, (n,))`. |
| `IndependentStudentT has no mean for df <= 1, got df=..., so its expected excess and conditional values at risk are infinite; use df > 1` | Tail methods of a Student-t head with `df <= 1`. | Build the head with `df > 1`, or use quantiles. |
| `upper_cvar takes one level, e.g. 0.95, got ...; call it once per level` | A tuple or a 1-d tensor of levels (the same for `lower_cvar`). | One call per level, or `export_onnx(upper_cvar=(...))`. |
| `upper_cvar takes a sequence of levels, e.g. upper_cvar=(0.95,), got` | `export_onnx(upper_cvar=0.95)` (the same for `lower_cvar`). | `upper_cvar=(0.95,)`. |
| `... has no closed-form conditional value at risk (head.has_cvar is False); drop upper_cvar= and lower_cvar=` | Tail outputs requested from a head without `has_cvar`. | Drop them, or serve quantiles and `noise_input=True` to estimate them. |
| `IndependentSplineQuantile needs an odd int num_knots >= 3, so that the median is a knot` | An even or too small `num_knots`. | An odd number, or `levels=(...)` for any increasing levels inside (0, 1). |
| `IndependentHistogram needs bounds: pass bounds=(low, high)` | `IndependentHistogram()` without `bounds`. | `bounds=(low, high)` in original units, or `bounds="auto"` and `head.estimate_target_stats_(y_train)`. |
| `IndependentHistogram(bounds='auto') has no bounds yet: call head.estimate_target_stats_(y_train) first` | A forward pass or a method before the bounds were estimated. | `head.estimate_target_stats_(y_train)` once, before training; `load_state_dict` restores them. |
| `... has no closed-form KL divergence` | `kl_divergence` on a family without a closed form (Student-t, mixtures, ...). | Estimate it by Monte Carlo with `rsample`, or pick a head whose catalog row says KL yes. |
| `kleros.metrics.pit needs targets observed at y, got ... right-censored targets` | `pit` on a right-censored head with `uncensored=0` rows. | Keep the uncensored rows: `keep = params['uncensored'] == 1`, then index `params` and `y` with it. |
| `kleros.metrics.reliability needs a classifier` | `reliability` on a head over values. | Use `kleros.metrics.pit` or `kleros.metrics.coverage`. |
| `kleros.metrics.pit takes the head object as its first argument` | Arguments in the wrong order. | `pit(head, params, y)`. |
| `kleros.metrics.energy_score measures differences on the real line, got angles from IndependentVonMises` | `energy_score` or `variogram_score` on angles. | Score angles with `head.nll`, `kleros.metrics.pit`, `coverage` or `interval_score`. |

## Warnings

| Message starts with | Cause | Fix |
|---|---|---|
| `IndependentBetaBinomial sums its cdf and quantiles over a table of up to ... trials, the total_count of the constructor; params have total_count up to ..., whose cdf and quantiles are NaN. Pass max_total_count=... to the constructor.` | A per-row `total_count` larger than the constructor's, with `max_total_count=None`: the table derived from the constructor does not cover it. Warned on the first loss and at export. | Pass the `max_total_count=` the message gives to the constructor. |
| `... fit_posterior_ stopped after max_iter=... steps before the bound changed by less than tol=...` | A classification fit whose majorize-minimize steps did not converge; the posterior is the last step, never worse than the start. | Pass a larger `max_iter=`, or a larger `tol=` if the fit is close enough. |
| `... observed targets of this batch lie outside the bounds ... of IndependentHistogram: train_nll clamps them to the nearest bound` | Targets beyond `bounds`, on the first batch of a loss. | Wider `bounds`, or `bounds="auto"` on all the training targets; ignore it for known outliers. |
| `NLLLoss: the targets of ... in standardised units, expected about 0 and 1` | Targets far from order one for the head's statistics: `estimate_target_stats_` was not called, or was called on other units. | `head.estimate_target_stats_(y_train)` before training, or pass `target_loc=` and `target_scale=`. |
| `NLLLoss: the targets of ... in standardised units, expected about 1` | The same for a scale-only head (positive or count targets). | `head.estimate_target_stats_(y_train)`, or pass `target_scale=`. |
| `EnsembleAverageDistribution.log_prob and nll are the density of the average distribution and are called with gradients enabled in training mode` | A loss written by hand on `head.nll` or `head.log_prob` of the average of an ensemble, or an evaluation in training mode. | Train with `NLLLoss(head.member)` and `head.member_target(y)`; evaluate under `model.eval()` or `torch.no_grad()`. |
| `...: prior_scale=... gives a prior predictive spread of ... Pass prior_scale≈` | A last-layer head whose features are far from order 1 per dimension (unnormalised activations, or `RandomFourierFeatures`, whose outputs have norm 1). | Pass the suggested `prior_scale=` (`prior_scale=1.0` behind `RandomFourierFeatures`), or rescale the features. |
| `... the shared covariance gives every class the same epistemic width` | Very imbalanced classes for `VariationalDiscriminativeClassificationCategorical`. | `VariationalGenerativeClassificationCategorical`, or rebalance the batches. |
| `... the mean-field probs are approximate` | Export of a discriminative last-layer head with 100+ classes and large logit variance. | `export_onnx(..., noise_input=True)` and average the one-hot draws. |
| `... the epistemic score can miss out-of-distribution inputs` | Export of `epistemic_stddev` with fewer than 64 features. | Serve the maximum of `probs`, or use more features. |
| `...: the inducing points were never initialised` | A sparse GP head trained or exported without `init_inducing_`. | `head.init_inducing_(backbone(x_train))` under `torch.no_grad()` before training. |
| `...: num_inducing=... < 2 * num_categories` | Export of `SparseGPClassificationCategorical` with fewer than two inducing points per class: some classes look unfamiliar on their own training inputs. | Build the head with `num_inducing >= 2 * num_categories`. |
| `...: the lengthscale ... exceeds the largest distance between inducing points` | Export of a sparse GP head whose kernel is wider than its inducing points: every input looks close. | Train longer, or call `init_inducing_` on features that cover the data. |

NaN losses are not an error message but have the same short list of causes: targets out of
support with `validate=False`, a learning rate too high for the target scale (call
`estimate_target_stats_`), or float16 arithmetic in the head (use `torch.autocast`).
