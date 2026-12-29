"""Export models that end in a distribution head to ONNX graphs and PyTorch programs."""

import json
import logging
import os
import warnings
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import torch
from torch import Tensor, nn

from kleros._typing import Noise, Params
from kleros.layers.bayesian._base import BayesianModule
from kleros.layers.heads._base import DistributionHead, _levels

__all__ = ["ServedProgram", "export_onnx", "export_pt2", "find_head", "load_pt2"]


def find_head(model: nn.Module) -> DistributionHead:
    """Return the outermost distribution head of a model.

    A head nested inside another head does not count; the outer one is returned.
    :func:`export_onnx` calls this when ``head=`` is not given.

    Parameters
    ----------
    model : torch.nn.Module
        A model that contains exactly one outermost head.

    Returns
    -------
    DistributionHead
        The head.

    Raises
    ------
    ValueError
        If the model has no head, or several outermost heads.

    See Also
    --------
    export_onnx : Uses the head to compute the served outputs.

    Examples
    --------
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> model = nn.Sequential(nn.Linear(4, head.input_size), head)
    >>> kleros.serving.find_head(model) is head
    True
    """
    found: list[DistributionHead] = []

    def visit(module: nn.Module) -> None:
        if isinstance(module, DistributionHead):
            found.append(module)
            return
        for child in module.children():
            visit(child)

    visit(model)
    if len(found) != 1:
        what = "no distribution head" if not found else f"{len(found)} outermost heads"
        raise ValueError(f"find_head found {what} in the model; pass head= explicitly")
    return found[0]


def _quantile_name(q: float) -> str:
    """Output name of a quantile level, without exponents (SPEC §14): 0.025 -> ``p2_5``."""
    dec = (Decimal(repr(float(q))) * 100).normalize()
    s = format(dec, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "p" + s.replace(".", "_")


class _Served(nn.Module):
    """The exported module: the model, then summaries, quantiles and tail means."""

    def __init__(
        self,
        model: nn.Module,
        head: DistributionHead,
        summaries: tuple[str, ...],
        levels: list[float],
        include_params: bool,
        noise_names: tuple[str, ...] | None,
        n_inputs: int,
        upper_levels: list[float],
        lower_levels: list[float],
    ) -> None:
        super().__init__()
        self.model = model
        object.__setattr__(self, "head", head)
        self.summaries = summaries
        self.levels = levels
        self.upper_levels = upper_levels
        self.lower_levels = lower_levels
        self.include_params = include_params
        self.noise_names = noise_names
        self.n_inputs = n_inputs

    def forward(self, *args: Tensor) -> tuple[Tensor, ...]:
        head: DistributionHead = self.__dict__["head"]
        inputs, rest = args[: self.n_inputs], args[self.n_inputs :]
        p: Params = self.model(*inputs)
        out: list[Tensor] = []
        for name in self.summaries:
            out.append(getattr(head, name)(p))  # a summary is a head method of that name
        if self.levels:
            qs = head.quantiles(p, self.levels)
            out.extend(qs[..., i] for i in range(len(self.levels)))
        for tail, upper in ((self.upper_levels, True), (self.lower_levels, False)):
            if tail:
                cv = head._cvar_checked(p, tail, upper=upper)
                out.extend(cv[..., i] for i in range(len(tail)))
        if self.include_params:
            out.extend(p[name] for name, *_ in head._layout)
        if rest:
            noise: Noise = (
                rest[0]
                if self.noise_names is None
                else dict(zip(self.noise_names, rest, strict=True))
            )
            out.append(head.transform_noise(p, noise))
        return tuple(out)


@contextmanager
def _eval_mode(model: nn.Module) -> Iterator[None]:
    # Bayesian modules export their posterior mean, also inside kleros.infer.mc_sample, so
    # that exported graphs stay deterministic (SPEC §12). Sparse GP heads compute the
    # inverse Cholesky factor of their inducing points once, as a constant: ONNX has no
    # Cholesky (design 0006, D5). IndependentStudentTLearnedDf freezes its df, and
    # IndependentStable its alpha and beta, so that their quantiles are constants of the
    # graph (design 0013, D7; design 0028). Each of them has _export_constants; found by
    # name, so that serving imports none of them (design 0044).
    modes = [(m, m.training) for m in model.modules()]
    samplers = [(m, m._mc_sample) for m in model.modules() if isinstance(m, BayesianModule)]
    try:
        model.eval()
        for m, _ in samplers:
            m._mc_sample = False
        with torch.no_grad(), ExitStack() as constants:
            for sub in model.modules():
                export_constants = getattr(sub, "_export_constants", None)
                if export_constants is not None:
                    constants.enter_context(export_constants())
            yield
    finally:
        for module, mode in modes:
            module.training = mode
        for m, flag in samplers:
            m._mc_sample = flag


def _require_export() -> None:
    try:
        import onnx  # noqa: F401 - the dynamo exporter needs it
        import onnxscript  # noqa: F401 - the dynamo exporter needs it
    except ImportError as err:
        raise ImportError(
            "export_onnx needs onnx and onnxscript; install the [export] extra: "
            "pip install 'torch-kleros[export]'"
        ) from err


def export_onnx(
    model: nn.Module,
    example_inputs: Tensor | tuple[Tensor, ...],
    path: str | os.PathLike[str],
    *,
    summaries: Sequence[str] | None = None,
    quantiles: Sequence[float] | None = None,
    upper_cvar: Sequence[float] = (),
    lower_cvar: Sequence[float] = (),
    include_params: bool = False,
    input_names: Sequence[str] | None = None,
    head: DistributionHead | None = None,
    dynamic_batch: bool = True,
    noise_input: bool = False,
    **export_kwargs: object,
) -> None:
    """Export a model that ends in a head to a deterministic ONNX graph.

    The graph computes the head's summaries and quantiles (and optionally its distribution
    parameters and samples from caller-drawn noise) directly from the model's inputs.
    The model is exported in ``eval()`` mode under ``torch.no_grad()``; previous modes are
    restored afterwards.

    Read more in the :ref:`User Guide <serving>`.

    Parameters
    ----------
    model : torch.nn.Module
        The model. Called as ``model(*example_inputs)``, it must return the head's
        distribution parameters.
    example_inputs : Tensor or tuple of Tensor
        Positional inputs of ``model.forward``. With ``dynamic_batch=True`` each needs a
        batch size of at least 2, because ``torch.export`` specialises size-1 dims.
    path : str or os.PathLike
        Output file.
    summaries : sequence of str, default=None
        Names among ``head.supported_summaries()``, for example ``("mean", "stddev")``.
        ``None`` means ``head.default_summaries()``.
    quantiles : sequence of float, default=None
        Distinct levels in ``(0, 1)``, each served as an output named ``"p"`` plus the
        level in percent, with ``_`` as decimal point: 0.5 gives ``"p50"``, 0.025 gives
        ``"p2_5"``. ``None`` means ``head.default_quantiles()``.
    upper_cvar, lower_cvar : sequence of float, default=()
        Distinct levels in ``(0, 1)`` of the conditional values at risk of the upper
        tail (``head.upper_cvar``) and of the lower tail (``head.lower_cvar``), each
        served as an output named ``"upper_cvar"`` or ``"lower_cvar"`` plus the level
        in percent as for quantiles: 0.95 gives ``"upper_cvar95"``. Only for heads with
        ``has_cvar``, but :class:`~kleros.layers.IndependentJohnsonSU`, which computes them
        only in PyTorch.
    include_params : bool, default=False
        Also export the distribution parameters as ``"params.<name>"``.
    input_names : sequence of str, default=None
        Names of the inputs. ``None`` means ``("x",)``; required with several inputs.
    head : DistributionHead, default=None
        The head. ``None`` means :func:`find_head` of ``model``.
    dynamic_batch : bool, default=True
        Make dim 0 of every input dynamic.
    noise_input : bool, default=False
        Add the input ``"noise"`` (``"noise.<name>"`` for multi-part noise) of shape
        ``(S, *batch_shape, *event_shape)`` with a dynamic ``S``, and the output
        ``"sample"`` computed by ``head.transform_noise``. The caller draws the noise
        (for example with ``head.base_noise``), so the graph stays deterministic.
    **export_kwargs
        Passed to :func:`torch.onnx.export`, for example ``opset_version`` or
        ``dynamic_shapes``.

    Raises
    ------
    ImportError
        If the ``[export]`` extra is missing.
    TypeError
        If ``upper_cvar`` or ``lower_cvar`` is a number rather than a sequence of levels.
    ValueError
        If a summary is unsupported, a level is invalid, ``upper_cvar`` or ``lower_cvar``
        is given for a head without ``has_cvar``, for
        :class:`~kleros.layers.IndependentJohnsonSU`, or is infinite (no mean, as
        ``upper_cvar`` of :class:`~kleros.layers.IndependentLevy`), nothing would be
        exported, the input names or batch sizes are wrong, or the model does not end in
        the head.

    See Also
    --------
    find_head : How the head is found.

    Notes
    -----
    The ONNX metadata key ``"kleros"`` holds JSON with ``kleros_version``,
    ``torch_version``, ``opset_version``, the head's class name and constructor arguments
    (without ``target_loc`` and ``target_scale``, which are baked into the graph), the
    input names and shapes, and the output names and shapes with the exact float level
    of each quantile and conditional value at risk. Dynamic dims appear as ``"batch"``
    and ``"samples"``.

    Examples
    --------
    >>> import tempfile, os
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> model = nn.Sequential(nn.Linear(4, head.input_size), head)
    >>> path = os.path.join(tempfile.mkdtemp(), "model.onnx")
    >>> kleros.serving.export_onnx(model, torch.randn(8, 4), path, quantiles=(0.1, 0.9))
    >>> import onnx
    >>> [o.name for o in onnx.load(path).graph.output]
    ['mean', 'p10', 'p90']
    """
    _require_export()
    with _eval_mode(model):
        plan = _prepare(
            model,
            example_inputs,
            summaries=summaries,
            quantiles=quantiles,
            upper_cvar=upper_cvar,
            lower_cvar=lower_cvar,
            include_params=include_params,
            input_names=input_names,
            head=head,
            dynamic_batch=dynamic_batch,
            noise_input=noise_input,
            dynamic_shapes=export_kwargs.pop("dynamic_shapes", None),
        )
        kwargs: dict[str, Any] = dict(export_kwargs)
        kwargs.setdefault("verbose", False)
        if plan.dynamic_shapes is not None:
            kwargs["dynamic_shapes"] = plan.dynamic_shapes
        registration = logging.getLogger("torch.onnx._internal.exporter._registration")
        level = registration.level
        try:
            with warnings.catch_warnings():
                # Every input shares the one "batch" dim on purpose; the exporter warns.
                warnings.filterwarnings("ignore", message=".*shares the same shape constraints.*")
                # The exporter logs one warning per optional torchvision op it cannot find.
                registration.setLevel(logging.ERROR)
                program = torch.onnx.export(
                    plan.served,
                    plan.args,
                    dynamo=True,
                    input_names=plan.input_names,
                    output_names=plan.output_names,
                    **kwargs,
                )
        finally:
            registration.setLevel(level)
        if program is None:  # only with dynamo=False, which export_onnx never uses
            raise RuntimeError("torch.onnx.export returned no program")
        outputs = plan.served(*plan.args)

    _rename_clashing_values(program.model.graph, plan.input_names + plan.output_names)
    opset = next((v for domain, v in program.model.opset_imports.items() if domain == ""), None)
    meta = _metadata(plan, outputs, {"opset_version": opset})
    program.model.metadata_props["kleros"] = json.dumps(meta)
    program.save(os.fspath(path))


def _rename_clashing_values(graph: Any, names: Sequence[str]) -> None:
    """Rename intermediate values that carry the name of a graph input or output.

    The exporter names a value after the op that makes it (``torch.mean`` gives "mean"), and
    then renames the graph outputs; a value of the backbone could so share the name of an
    output such as "mean", and onnxruntime refuses the duplicate. Folded constants become
    initializers with such names too.
    """
    reserved = set(names)
    ends = {id(v) for v in [*graph.inputs, *graph.outputs]}
    taken = {v.name for node in graph for v in node.outputs} | {v.name for v in graph.inputs}
    taken |= set(graph.initializers)

    def fresh(name: str) -> str:
        i = 1
        while f"{name}_{i}" in taken:
            i += 1
        taken.add(f"{name}_{i}")
        return f"{name}_{i}"

    for node in graph:
        for value in node.outputs:
            if value.name in reserved and id(value) not in ends:
                value.name = fresh(value.name)
    # Constants of the model (folded by the exporter) are initializers, keyed by name.
    for name in [n for n in graph.initializers if n in reserved]:
        value = graph.initializers.pop(name)
        value.name = fresh(name)
        graph.register_initializer(value)


@dataclass
class _Plan:
    """What an exporter needs: the served module, its example arguments and their names."""

    served: _Served
    args: tuple[Tensor, ...]
    input_names: list[str]  # model inputs, then noise parts
    output_names: list[str]
    dynamic_shapes: tuple[object, ...] | None  # already wrapped for the served *args
    dynamic_batch: bool


def _given(levels: Sequence[float]) -> bool:
    """Return whether ``levels`` asks for outputs: any non-empty value, or a scalar."""
    return not isinstance(levels, Sequence) or len(levels) > 0


def _prepare(
    model: nn.Module,
    example_inputs: Tensor | tuple[Tensor, ...],
    *,
    summaries: Sequence[str] | None,
    quantiles: Sequence[float] | None,
    upper_cvar: Sequence[float],
    lower_cvar: Sequence[float],
    include_params: bool,
    input_names: Sequence[str] | None,
    head: DistributionHead | None,
    dynamic_batch: bool,
    noise_input: bool,
    dynamic_shapes: object,
) -> _Plan:
    """Validate the arguments shared by the exporters and build the served module.

    Call it inside ``_eval_mode(model)``.
    """
    inputs = (example_inputs,) if isinstance(example_inputs, Tensor) else tuple(example_inputs)
    if not inputs or not all(isinstance(t, Tensor) for t in inputs):
        raise ValueError("example_inputs must be a tensor or a non-empty tuple of tensors")
    if input_names is None:
        if len(inputs) > 1:
            raise ValueError(
                f"the model takes {len(inputs)} inputs, so pass input_names=(...) with "
                f"{len(inputs)} names"
            )
        names = ["x"]
    else:
        names = list(input_names)
        if len(names) != len(inputs) or len(set(names)) != len(names):
            raise ValueError(
                f"input_names must hold {len(inputs)} distinct names, got {list(input_names)}"
            )
    if dynamic_batch:
        small = [n for n, t in zip(names, inputs, strict=True) if t.ndim == 0 or t.shape[0] < 2]
        if small:
            raise ValueError(
                f"with dynamic_batch=True every example input needs batch size >= 2, because "
                f"torch.export specialises size-1 dims; got too small inputs {small}"
            )

    head = find_head(model) if head is None else head
    chosen = head.default_summaries() if summaries is None else tuple(summaries)
    for s in chosen:
        if s not in head.supported_summaries():
            hint = head._summary_hint(s) or (
                "; pass quantile levels with quantiles=" if s.startswith("p") else ""
            )
            raise ValueError(
                f"{head._call_repr()} does not support the summary {s!r}; supported: "
                f"{list(head.supported_summaries())}{hint}"
            )
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"summaries must be distinct, got {list(chosen)}")
    levels = (
        list(head.default_quantiles())
        if quantiles is None
        else (_levels(quantiles) if len(quantiles) else [])
    )
    # A single float is checked by _levels, which says to pass a sequence.
    upper_levels = _levels(upper_cvar, "upper_cvar") if _given(upper_cvar) else []
    lower_levels = _levels(lower_cvar, "lower_cvar") if _given(lower_cvar) else []
    if (upper_levels or lower_levels) and not head.has_cvar:
        raise ValueError(
            f"{head._call_repr()} has no closed-form conditional value at risk "
            "(head.has_cvar is False); drop upper_cvar= and lower_cvar="
        )
    if (upper_levels or lower_levels) and head._serve_tail_error is not None:
        raise ValueError(
            f"{head._call_repr()} does not serve its conditional values at risk: "
            f"{head._serve_tail_error}"
        )
    no_tails = not upper_levels and not lower_levels
    if not chosen and not levels and no_tails and not include_params and not noise_input:
        raise ValueError(
            "nothing to export: pass summaries, quantiles, upper_cvar, lower_cvar, "
            "include_params or noise"
        )

    p = model(*inputs)
    specs = {n: spec for n, spec, *_ in head._layout}
    if type(p) is not dict or sorted(p) != sorted(specs):
        got = sorted(p) if isinstance(p, dict) else type(p).__name__
        raise ValueError(
            f"the model must end in the head and return its distribution parameters "
            f"{sorted(specs)}, got {got}; make the head the last module of the model"
        )
    _, batch = head._check_params(p)
    if not batch or batch[0] != inputs[0].shape[0]:
        raise ValueError(
            f"the head's batch shape {list(batch)} does not start with the batch size "
            f"{inputs[0].shape[0]} of the first input; make the head the last module"
        )
    for message in head._export_warnings(p, chosen):
        warnings.warn(message, UserWarning, stacklevel=3)
    # An infinite tail (no mean) raises its ValueError here, not wrapped by the tracer.
    with torch.no_grad():
        for tail_levels, upper in ((upper_levels, True), (lower_levels, False)):
            if tail_levels:
                head._cvar_checked(p, tail_levels, upper=upper)
        # IndependentStable finds its quantile constants with a solver in torch and caches
        # them: computed here, eagerly, the tracer sees the cached constants only.
        if levels:
            head.quantiles(p, levels)

    noise_names: tuple[str, ...] | None = head._noise_names
    noise_args: list[Tensor] = []
    noise_labels: list[str] = []
    if noise_input:
        drawn = head.base_noise(p, (2,), torch.Generator(device=inputs[0].device))
        if isinstance(drawn, dict):
            assert noise_names is not None
            noise_args = [drawn[n] for n in noise_names]
            noise_labels = [f"noise.{n}" for n in noise_names]
        else:
            noise_args, noise_labels = [drawn], ["noise"]
        taken = sorted(set(names) & set(noise_labels))
        if taken:
            raise ValueError(
                f"noise_input=True adds the inputs {noise_labels}, but input_names already "
                f"holds {taken}; rename those model inputs"
            )

    served = _Served(
        model,
        head,
        chosen,
        levels,
        include_params,
        noise_names,
        len(inputs),
        upper_levels,
        lower_levels,
    ).eval()
    output_names = list(chosen) + [_quantile_name(q) for q in levels]
    output_names += ["upper_cvar" + _quantile_name(q)[1:] for q in upper_levels]
    output_names += ["lower_cvar" + _quantile_name(q)[1:] for q in lower_levels]
    if include_params:
        output_names += [f"params.{n}" for n in specs]
    if noise_input:
        output_names.append("sample")

    if dynamic_batch and dynamic_shapes is None:
        batch_dim = torch.export.Dim("batch", min=1)
        sample_dim = torch.export.Dim("samples", min=1)
        dyn: list[dict[int, Any]] = [{0: batch_dim} for _ in inputs]
        dyn += [{0: sample_dim, 1: batch_dim} for _ in noise_args]
        dynamic_shapes = tuple(dyn)
    wrapped: tuple[object, ...] | None = None
    if dynamic_shapes is not None:
        if not isinstance(dynamic_shapes, tuple | list):
            raise ValueError(
                "dynamic_shapes must be a tuple with one entry per input (model inputs, then "
                f"noise parts), got {type(dynamic_shapes).__name__}"
            )
        # The served module takes *args, which torch.export sees as one tuple argument.
        wrapped = (tuple(dynamic_shapes),)
    return _Plan(
        served=served,
        args=tuple(inputs) + tuple(noise_args),
        input_names=names + noise_labels,
        output_names=output_names,
        dynamic_shapes=wrapped,
        dynamic_batch=dynamic_batch,
    )


def _metadata(
    plan: _Plan, outputs: Sequence[Tensor], extra: dict[str, object]
) -> dict[str, object]:
    """Return the ``"kleros"`` metadata of an exported program (SPEC §14)."""
    import kleros

    served = plan.served
    head: DistributionHead = served.__dict__["head"]

    def shape_of(t: Tensor, dims: dict[int, str]) -> list[int | str]:
        return [dims.get(i, int(d)) for i, d in enumerate(t.shape)]

    in_dims: dict[int, str] = {0: "batch"} if plan.dynamic_batch else {}
    noise_dims: dict[int, str] = {0: "samples", 1: "batch"} if plan.dynamic_batch else {}
    n_summaries = len(served.summaries)
    # Quantiles, then upper and lower tail means, each output with its exact float level.
    levels = served.levels + served.upper_levels + served.lower_levels
    out_meta: list[dict[str, object]] = []
    for i, (oname, t) in enumerate(zip(plan.output_names, outputs, strict=True)):
        dims = noise_dims if oname == "sample" else in_dims
        entry: dict[str, object] = {"name": oname, "shape": shape_of(t, dims)}
        if n_summaries <= i < n_summaries + len(levels):
            entry["level"] = levels[i - n_summaries]
        out_meta.append(entry)
    return {
        "kleros_version": kleros.__version__,
        "torch_version": torch.__version__,
        **extra,
        "head": {"class": type(head).__name__, "kwargs": head._constructor_kwargs()},
        "inputs": [
            {"name": n, "shape": shape_of(t, noise_dims if i >= served.n_inputs else in_dims)}
            for i, (n, t) in enumerate(zip(plan.input_names, plan.args, strict=True))
        ],
        "outputs": out_meta,
    }


_METADATA_FILE = "kleros.json"  # extra file of an ExportedProgram archive
_AOTI_DIR = "data/aotinductor/"  # present in AOTInductor packages only


def export_pt2(
    model: nn.Module,
    example_inputs: Tensor | tuple[Tensor, ...],
    path: str | os.PathLike[str],
    *,
    summaries: Sequence[str] | None = None,
    quantiles: Sequence[float] | None = None,
    upper_cvar: Sequence[float] = (),
    lower_cvar: Sequence[float] = (),
    include_params: bool = False,
    input_names: Sequence[str] | None = None,
    head: DistributionHead | None = None,
    dynamic_batch: bool = True,
    noise_input: bool = False,
    aoti: bool = False,
    inductor_configs: dict[str, object] | None = None,
    **export_kwargs: object,
) -> None:
    """Export a model that ends in a head to a PyTorch ``.pt2`` program.

    The program computes the same outputs as :func:`export_onnx`, with the same names,
    from the model's inputs, and runs in PyTorch without ONNX. With ``aoti=False`` it is
    a :func:`torch.export` program; with ``aoti=True`` AOTInductor compiles it ahead of
    time into native kernels for this machine, faster and loadable from C++ without
    Python. :func:`load_pt2` loads either. The model is exported in ``eval()`` mode under
    ``torch.no_grad()``; previous modes are restored afterwards.

    Read more in the :ref:`User Guide <serving-pt2>`.

    Parameters
    ----------
    model : torch.nn.Module
        The model. Called as ``model(*example_inputs)``, it must return the head's
        distribution parameters.
    example_inputs : Tensor or tuple of Tensor
        Positional inputs of ``model.forward``, on the device the program will run on.
        With ``dynamic_batch=True`` each needs a batch size of at least 2, because
        ``torch.export`` specialises size-1 dims.
    path : str or os.PathLike
        Output file, by convention with the suffix ``.pt2``.
    summaries : sequence of str, default=None
        Names among ``head.supported_summaries()``. ``None`` means
        ``head.default_summaries()``.
    quantiles : sequence of float, default=None
        Distinct levels in ``(0, 1)``, served as ``"p50"``, ``"p2_5"``, ... as in
        :func:`export_onnx`. ``None`` means ``head.default_quantiles()``.
    upper_cvar, lower_cvar : sequence of float, default=()
        Levels of the conditional values at risk, served as ``"upper_cvar95"``,
        ``"lower_cvar5"``, ... as in :func:`export_onnx`.
    include_params : bool, default=False
        Also serve the distribution parameters as ``"params.<name>"``.
    input_names : sequence of str, default=None
        Names of the inputs. ``None`` means ``("x",)``; required with several inputs.
    head : DistributionHead, default=None
        The head. ``None`` means :func:`find_head` of ``model``.
    dynamic_batch : bool, default=True
        Make dim 0 of every input dynamic.
    noise_input : bool, default=False
        Add the input ``"noise"`` (``"noise.<name>"`` for multi-part noise) and the
        output ``"sample"``, as in :func:`export_onnx`.
    aoti : bool, default=False
        Compile with AOTInductor. Needs a C++ compiler, takes seconds to a minute, and
        the package only runs on the same kind of machine (CPU architecture, or CUDA
        device) with the same torch version.
    inductor_configs : dict of str to object, default=None
        Passed to :func:`torch._inductor.aoti_compile_and_package` when ``aoti=True``.
    **export_kwargs
        Passed to :func:`torch.export.export`, for example ``strict`` or
        ``dynamic_shapes``.

    Raises
    ------
    TypeError
        If ``upper_cvar`` or ``lower_cvar`` is a number rather than a sequence of levels.
    ValueError
        If a summary is unsupported, a level is invalid, ``upper_cvar`` or ``lower_cvar``
        is given for a head without ``has_cvar``, for
        :class:`~kleros.layers.IndependentJohnsonSU`, or is infinite (no mean, as
        ``upper_cvar`` of :class:`~kleros.layers.IndependentLevy`), nothing would be
        exported, the input names or batch sizes are wrong, the model does not end in
        the head, or ``inductor_configs`` is given without ``aoti=True``.

    See Also
    --------
    load_pt2 : Load the program and call it with named inputs.
    export_onnx : The same outputs as an ONNX graph, for runtimes outside PyTorch.

    Notes
    -----
    The metadata of :func:`export_onnx` (without ``opset_version``) is stored as JSON,
    with ``"format"`` set to ``"exported_program"`` or ``"aoti"``: in the archive file
    ``kleros.json``, or in the AOTInductor package metadata under the key ``"kleros"``,
    which ``AOTIModelPackageLoader::get_metadata`` also reads from C++. A
    ``torch.export`` program reproduces eager results exactly; AOTInductor fuses
    operations, so its results can differ in the last digits. Programs are tied to the
    torch version that exported them; export again after upgrading torch.

    Examples
    --------
    >>> import tempfile, os
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> model = nn.Sequential(nn.Linear(4, head.input_size), head)
    >>> path = os.path.join(tempfile.mkdtemp(), "model.pt2")
    >>> kleros.serving.export_pt2(model, torch.randn(8, 4), path, quantiles=(0.1, 0.9))
    >>> program = kleros.serving.load_pt2(path)
    >>> program.output_names
    ('mean', 'p10', 'p90')
    >>> program(torch.randn(3, 4))["p90"].shape
    torch.Size([3, 1])
    """
    if inductor_configs is not None and not aoti:
        raise ValueError("inductor_configs only applies with aoti=True; pass aoti=True or drop it")
    with _eval_mode(model):
        plan = _prepare(
            model,
            example_inputs,
            summaries=summaries,
            quantiles=quantiles,
            upper_cvar=upper_cvar,
            lower_cvar=lower_cvar,
            include_params=include_params,
            input_names=input_names,
            head=head,
            dynamic_batch=dynamic_batch,
            noise_input=noise_input,
            dynamic_shapes=export_kwargs.pop("dynamic_shapes", None),
        )
        kwargs: dict[str, Any] = dict(export_kwargs)
        if plan.dynamic_shapes is not None:
            kwargs["dynamic_shapes"] = plan.dynamic_shapes
        with warnings.catch_warnings():
            # Every input shares the one "batch" dim on purpose; torch.export warns.
            warnings.filterwarnings("ignore", message=".*shares the same shape constraints.*")
            program = torch.export.export(plan.served, plan.args, **kwargs)
        outputs = plan.served(*plan.args)
        meta = _metadata(plan, outputs, {"format": "aoti" if aoti else "exported_program"})
        text = json.dumps(meta)
        if aoti:
            configs: dict[str, Any] = dict(inductor_configs or {})
            custom = dict(configs.get("aot_inductor.metadata") or {})
            configs["aot_inductor.metadata"] = {**custom, "kleros": text}
            torch._inductor.aoti_compile_and_package(
                program, package_path=os.fspath(path), inductor_configs=configs
            )
        else:
            torch.export.save(program, os.fspath(path), extra_files={_METADATA_FILE: text})


class ServedProgram:
    """A program exported by :func:`export_pt2`, loaded for inference.

    Calling it runs the program under ``torch.no_grad()`` and returns its outputs by
    name, like an ONNX session: summaries, quantiles ``"pNN"``, ``"params.<name>"`` and
    ``"sample"``, as exported. Build it with :func:`load_pt2`.

    Read more in the :ref:`User Guide <serving-pt2>`.

    Parameters
    ----------
    run : callable
        The loaded program, called with the inputs in order.
    metadata : dict of str to object
        The ``"kleros"`` metadata written by :func:`export_pt2`.

    Attributes
    ----------
    metadata : dict of str to object
        Head class and constructor arguments, input and output names and shapes,
        quantile levels, ``"format"`` and the versions of kleros and torch.
    input_names, output_names : tuple of str
        Names of the inputs (model inputs, then noise parts) and of the outputs.
    format : {"exported_program", "aoti"}
        How the program was exported.

    See Also
    --------
    load_pt2 : Build it from a file.

    Examples
    --------
    >>> import tempfile, os
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.IndependentNormal(event_shape=1)
    >>> model = nn.Sequential(nn.Linear(4, head.input_size), head)
    >>> path = os.path.join(tempfile.mkdtemp(), "model.pt2")
    >>> kleros.serving.export_pt2(model, torch.randn(8, 4), path, noise_input=True)
    >>> program = kleros.serving.load_pt2(path)
    >>> program.input_names
    ('x', 'noise')
    >>> out = program({"x": torch.randn(3, 4), "noise": torch.randn(5, 3, 1)})
    >>> out["sample"].shape
    torch.Size([5, 3, 1])
    """

    def __init__(self, run: Callable[..., Sequence[Tensor]], metadata: dict[str, object]) -> None:
        self._run = run
        self.metadata = metadata
        inputs = metadata["inputs"]
        outputs = metadata["outputs"]
        assert isinstance(inputs, list) and isinstance(outputs, list)
        self.input_names: tuple[str, ...] = tuple(str(e["name"]) for e in inputs)
        self.output_names: tuple[str, ...] = tuple(str(e["name"]) for e in outputs)
        self.format = str(metadata["format"])

    def __call__(self, inputs: Tensor | Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Run the program and return its outputs by name.

        Parameters
        ----------
        inputs : Tensor or mapping of str to Tensor
            The inputs by name, as in :attr:`input_names`; a single tensor when the
            program has one input. Shapes and dtypes follow the example inputs of the
            export, with any batch size when the batch dim is dynamic.

        Returns
        -------
        dict of str to Tensor
            The outputs, keyed by :attr:`output_names`.

        Raises
        ------
        ValueError
            If the input names differ from :attr:`input_names`.
        """
        feeds = {self.input_names[0]: inputs} if isinstance(inputs, Tensor) else dict(inputs)
        if sorted(feeds) != sorted(self.input_names):
            raise ValueError(
                f"the program takes the inputs {list(self.input_names)}, got {sorted(feeds)}; "
                "pass a dict with exactly these names"
            )
        with torch.no_grad():
            outputs = self._run(*(feeds[n] for n in self.input_names))
        return dict(zip(self.output_names, outputs, strict=True))

    def __repr__(self) -> str:
        """Return the format and the names of the inputs and outputs."""
        head = self.metadata.get("head")
        cls = head.get("class") if isinstance(head, dict) else None
        return (
            f"ServedProgram({cls}, format={self.format!r}, inputs={list(self.input_names)}, "
            f"outputs={list(self.output_names)})"
        )


def load_pt2(path: str | os.PathLike[str]) -> ServedProgram:
    """Load a program written by :func:`export_pt2`, either format.

    Read more in the :ref:`User Guide <serving-pt2>`.

    Parameters
    ----------
    path : str or os.PathLike
        A file written by :func:`export_pt2`, with or without ``aoti=True``.

    Returns
    -------
    ServedProgram
        The program, called with named inputs, returning named outputs.

    Raises
    ------
    ValueError
        If the file was not written by :func:`export_pt2`.

    See Also
    --------
    export_pt2 : Write the file.

    Examples
    --------
    >>> import tempfile, os
    >>> import torch
    >>> import torch.nn as nn
    >>> import kleros
    >>> head = kleros.layers.IndependentGamma(event_shape=1)
    >>> model = nn.Sequential(nn.Linear(4, head.input_size), head)
    >>> path = os.path.join(tempfile.mkdtemp(), "model.pt2")
    >>> kleros.serving.export_pt2(model, torch.randn(8, 4), path)
    >>> program = kleros.serving.load_pt2(path)
    >>> program.metadata["head"]["class"], program.format
    ('IndependentGamma', 'exported_program')
    """
    fspath = os.fspath(path)
    try:
        with zipfile.ZipFile(fspath) as archive:
            is_aoti = any(_AOTI_DIR in name for name in archive.namelist())
    except zipfile.BadZipFile as err:
        raise ValueError(f"{fspath} is not a .pt2 archive written by export_pt2") from err
    text: object
    run: Callable[..., Sequence[Tensor]]
    if is_aoti:
        compiled = torch._inductor.aoti_load_package(fspath)
        text = compiled.get_metadata().get("kleros")
        run = compiled
    else:
        extra: dict[str, Any] = {_METADATA_FILE: ""}
        program = torch.export.load(fspath, extra_files=extra)
        text = extra[_METADATA_FILE] or None
        run = program.module()
    if not isinstance(text, str):
        raise ValueError(
            f"{fspath} has no kleros metadata; write it with kleros.serving.export_pt2"
        )
    metadata = json.loads(text)
    assert isinstance(metadata, dict)
    return ServedProgram(run, metadata)
