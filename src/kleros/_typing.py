"""Type aliases shared by the public signatures."""

from torch import Tensor

#: The distribution parameters returned by a head: a plain ``dict`` of tensors.
Params = dict[str, Tensor]

#: Standard random draws for ``transform_noise``: one tensor, or a dict for multi-part noise.
Noise = Tensor | dict[str, Tensor]

__all__ = ["Noise", "Params"]
