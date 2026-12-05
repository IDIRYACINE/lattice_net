"""MaxBlurPool: max_pool2d(k=3, s=1, p=1) -> fixed [1 2 1]^2/16 blur at stride 2.

Max first so the strongest value in each window survives the decimation, blur
second so the subsample does not alias (Zhang, ICML 2019). No parameters; the
kernel is a registered buffer. Always applied to the UNFOLDED tensor, between
stages -- blurring a folded tensor would mix neighbouring patches' interiors,
which is not what a resolution ladder is for.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaxBlurPool(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        k = torch.tensor([1.0, 2.0, 1.0])
        self.register_buffer("kernel", (torch.outer(k, k) / 16.0).expand(channels, 1, 3, 3).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        return F.conv2d(x, self.kernel.to(x.dtype), stride=2, padding=1, groups=self.channels)

    def extra_repr(self) -> str:
        return f"channels={self.channels}"
