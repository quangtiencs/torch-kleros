"""The cases of the heads in ``kleros.layers.heads.any_order_categorical``."""

import numpy as np
import torch
from scipy import special

import kleros
from cases._case import Case, Params


def _any_order_init(head: kleros.layers.DistributionHead) -> None:
    """Weights from a fixed generator: the reference rebuilds the same head."""
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for w in head.parameters():
            w.copy_(torch.randn(w.shape, generator=g, dtype=w.dtype))


def _any_order_case(e: int, c: int) -> Case:
    kwargs = {"event_shape": e, "num_categories": c, "hidden_size": 8}

    def reference(p: Params) -> "_AnyOrderReference":
        head = kleros.layers.AnyOrderCategorical(**kwargs)
        _any_order_init(head)
        return _AnyOrderReference(head, p)

    return Case(
        kleros.layers.AnyOrderCategorical,
        kwargs,
        reference,  # type: ignore[arg-type]
        None,
        None,
        False,
        torch_equivalent=False,
        discrete=True,
        nominal=True,
        any_order=True,
        extra={"init": _any_order_init},
    )


class _AnyOrderReference:
    """The chain of AnyOrderCategorical in numpy float64, one row and one label at a time."""

    def __init__(self, head: kleros.layers.DistributionHead, params: Params) -> None:
        def arr(t: torch.Tensor) -> np.ndarray:
            return t.detach().double().numpy()

        self.e, self.c = head.event_shape[0], head.num_categories
        self.emb = arr(head.embedding).reshape(self.e, self.c + 1, -1)
        self.w1, self.b1 = arr(head.hidden.weight), arr(head.hidden.bias)
        self.w2, self.b2 = arr(head.output.weight), arr(head.output.bias)
        context = arr(params["context"])
        self.batch = context.shape[:-1]
        self.context = context.reshape(-1, context.shape[-1])

    def log_conditional(self, row: int, tokens: list[int]) -> np.ndarray:
        """log p(y_i = k | the labels whose token is not C), as [E, C]."""
        u = self.context[row] + sum(self.emb[j, t] for j, t in enumerate(tokens))
        u = u * special.expit(u)
        v = self.w1 @ u + self.b1
        v = v * special.expit(v)
        logits = (self.w2 @ v + self.b2).reshape(self.e, self.c)
        return logits - special.logsumexp(logits, axis=-1, keepdims=True)

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        flat = y.detach().double().numpy().reshape(-1, self.e)
        out = np.empty(len(flat))
        for row, labels in enumerate(flat):
            if not np.all((labels >= 0) & (labels < self.c) & (labels == np.floor(labels))):
                out[row] = -np.inf
                continue
            tokens, total = [self.c] * self.e, 0.0
            for i in range(self.e):
                total += self.log_conditional(row, tokens)[i, int(labels[i])]
                tokens[i] = int(labels[i])
            out[row] = total
        return torch.as_tensor(out.reshape(self.batch))

    def sample(self) -> torch.Tensor:
        rng = np.random.default_rng(1)
        out = np.empty((len(self.context), self.e))
        for row in range(len(self.context)):
            tokens = [self.c] * self.e
            for i in range(self.e):
                probs = np.exp(self.log_conditional(row, tokens)[i])
                tokens[i] = int(rng.choice(self.c, p=probs / probs.sum()))
            out[row] = tokens
        return torch.as_tensor(out.reshape(self.batch + (self.e,)))


def _cases() -> list[Case]:
    out: list[Case] = []
    out += [_any_order_case(3, 3), _any_order_case(4, 2)]
    return out


CASES = _cases()
