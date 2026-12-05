"""Two heads. Which one a config uses is not a styling choice.

GapHead is the ordinary one: global average pool -> Dropout -> Linear, and it
is what every config that has already cashed its effective width out into real
channels should use.

FoldedHead exists for the pure-lattice model, where the unfolded state is only
8 channels wide at the end. A GAP there would hand the classifier 8 numbers and
throw away every bit of effective width the lattice stages built -- the folded
representation is grid**2 * channels wide, and unfolding is exactly the
operation that collapses it. So FoldedHead pools INSIDE the patch (mean over
the patch interior, the last two dims of the folded tensor) and keeps the patch
axis as features: grid*grid*channels of them. It is structurally required
there, not a flourish.

Channel-major folding makes the flattened vector read feature-block by
feature-block: [f0 over all patches, f1 over all patches, ...].
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .fold import fold


class GapHead(nn.Module):
    def __init__(self, channels: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.channels = channels
        self.in_features = channels
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(x.mean(dim=(-1, -2))))

    def extra_repr(self) -> str:
        return f"channels={self.channels}"


class FoldedHead(nn.Module):
    def __init__(self, channels: int, grid: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.channels = channels
        self.grid = grid
        self.in_features = grid * grid * channels
        self.norm = nn.LayerNorm(self.in_features)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(self.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = fold(x, self.grid).mean(dim=(-1, -2))   # [B, channels*grid*grid]
        return self.fc(self.drop(self.norm(x.flatten(1))))

    def extra_repr(self) -> str:
        return f"channels={self.channels}, grid={self.grid}, in_features={self.in_features}"
