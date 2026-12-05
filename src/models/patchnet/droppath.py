"""DropPath (stochastic depth), per-sample, on a residual branch.

Training: with probability p the WHOLE sample's branch output is zeroed and the
survivors are scaled by 1/(1-p), so the expected branch contribution is
unchanged. Eval: exact identity, no randomness, no scaling.

Per-sample and not per-element on purpose. Per-element is dropout, which
perturbs a branch; per-sample deletes the branch for that image, so the network
is trained as an ensemble of depths and each residual op has to be individually
dispensable.

This is the same idea as the zero-initialised branch norms already in place
(see net._init_weights): the network begins as an identity and every branch has
to earn its contribution. DropPath keeps that pressure on for the whole run.

Placed immediately before the add, and ONLY on blocks that actually carry a
residual -- on a non-residual block there is no identity to fall back to and
dropping the branch would emit zeros.

Zero parameters, zero buffers: it never appears in state_dict, so a checkpoint
trained with it loads into a model built without it and vice versa.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"drop path probability {p} must be in [0, 1)")
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        # One Bernoulli per sample, broadcast over every other axis.
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep

    def extra_repr(self) -> str:
        return f"p={self.p:g}"
