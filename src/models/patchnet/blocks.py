"""The conventional blocks the op-list DSL can place.

ConvBlock is the yardstick block: a dense 3x3 with BatchNorm and ReLU, i.e.
what a small convnet is made of. SepBlock is its depthwise-separable
counterpart, normed and activated exactly like a LatticeStage so that a
grid == 1 lattice stage and a SepBlock are the same computation.

Both take a residual whenever a == b, and only then, and only then do they
carry a DropPath: it sits on the branch output immediately before the add, so
a dropped branch leaves the identity behind. `branch_norm` is a
property (a plain attribute alias would register the norm twice in state_dict)
and names the last normalisation on the branch -- the one whose output is added to the identity --
and is zero-initialised on residual blocks so the block starts as an exact
identity (see net._init_weights). Both activations map 0 -> 0, so a zeroed
branch norm really does give a zero branch, not a constant offset.

PatchStem and ConvMixerBlock are the ConvMixer baseline's two pieces (Trockman
& Kolter, TMLR 2023): a large-stride patch embedding, then blocks at constant
resolution. They use GELU + BatchNorm, as in the paper, not the family's
Hardswish + GroupNorm -- the point of the baseline is to be the published
recipe, not a restyled one.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .droppath import DropPath


class ConvBlock(nn.Module):
    """dense 3x3 (bias=False) -> BatchNorm2d -> ReLU, + identity when a == b.

    ln=True swaps BatchNorm2d for GroupNorm(1) and ReLU for GELU. It exists for
    one diagnostic pair (conv_base_ln / conv_lattice_ln): the backbone's own
    normalisation and activation, which every other configuration leaves at
    BN/ReLU, tested the way latelocal_bn tested the separable stages'. GroupNorm(1)
    is the family's layer norm (one divisor over the whole map, as in the lattice
    stage) and carries the same one affine per channel as BatchNorm, so the
    parameter count is unchanged; GELU(0) == 0, so a zeroed norm still gives a
    zero branch on the residual blocks.
    """

    def __init__(self, a: int, b: int, drop_path: float = 0.0, ln: bool = False) -> None:
        super().__init__()
        self.ln = ln
        self.conv = nn.Conv2d(a, b, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(1, b) if ln else nn.BatchNorm2d(b)
        self.act = nn.GELU() if ln else nn.ReLU(inplace=True)
        self.residual = a == b
        self.drop_path = DropPath(drop_path) if self.residual else None
        if self.residual:
            nn.init.zeros_(self.branch_norm.weight)

    @property
    def drop_path_rate(self) -> float:
        return self.drop_path.p if self.drop_path is not None else 0.0

    @property
    def branch_norm(self) -> nn.Module:
        return self.norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm(self.conv(x)))
        return self.drop_path(out) + x if self.residual else out

    def extra_repr(self) -> str:
        return f"residual={self.residual}, drop_path={self.drop_path_rate:g}, ln={self.ln}"


class SepBlock(nn.Module):
    """depthwise 3x3 -> GN(1) -> Hardswish -> pointwise 1x1 -> GN(1) -> Hardswish,
    + identity when a == b.

    bn=True swaps GroupNorm(1) for BatchNorm2d and Hardswish for ReLU, i.e. the
    normalisation and activation of ConvBlock, with the separable layers kept.
    It exists for one diagnostic (latelocal_bn): the conv_base -> latelocal rung
    changes layer type, norm, activation and depth at once and cost 0.055 AUC on
    breast; this isolates norm+activation from layer type."""

    def __init__(self, a: int, b: int, drop_path: float = 0.0, bn: bool = False) -> None:
        super().__init__()
        norm = (lambda ch: nn.BatchNorm2d(ch)) if bn else (lambda ch: nn.GroupNorm(1, ch))
        self.dw = nn.Conv2d(a, a, 3, padding=1, groups=a, bias=False)
        self.norm1 = norm(a)
        self.pw = nn.Conv2d(a, b, 1, bias=False)
        self.norm2 = norm(b)
        self.act = nn.ReLU(inplace=True) if bn else nn.Hardswish()
        self.bn = bn
        self.residual = a == b
        self.drop_path = DropPath(drop_path) if self.residual else None
        if self.residual:
            nn.init.zeros_(self.branch_norm.weight)

    @property
    def drop_path_rate(self) -> float:
        return self.drop_path.p if self.drop_path is not None else 0.0

    @property
    def branch_norm(self) -> nn.Module:
        return self.norm2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.dw(x)))
        out = self.act(self.norm2(self.pw(out)))
        return self.drop_path(out) + x if self.residual else out

    def extra_repr(self) -> str:
        return f"residual={self.residual}, bn={self.bn}, drop_path={self.drop_path_rate:g}"


class PatchStem(nn.Module):
    """ConvMixer patch embedding: Conv2d(a, dim, k=patch, s=patch) -> GELU -> BatchNorm.

    Divides resolution by `patch`. Never residual (it changes both channel
    count and resolution), so no DropPath and no branch-norm zeroing.
    bias=False because a BatchNorm follows, as everywhere else in the family;
    the reference ConvMixer keeps the redundant conv bias.
    """

    def __init__(self, a: int, dim: int, patch: int) -> None:
        super().__init__()
        self.patch = patch
        self.conv = nn.Conv2d(a, dim, patch, stride=patch, bias=False)
        self.act = nn.GELU()
        self.norm = nn.BatchNorm2d(dim)
        self.residual = False
        self.drop_path = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.act(self.conv(x)))

    def extra_repr(self) -> str:
        return f"patch={self.patch}"


class ConvMixerBlock(nn.Module):
    """ConvMixer block (Trockman & Kolter, TMLR 2023, arXiv:2201.09792):

        x = x + BN(GELU(depthwise kxk (x)))     # spatial mix, residual
        x =     BN(GELU(pointwise 1x1 (x)))     # channel mix, no residual

    The residual wraps ONLY the depthwise half; that is the paper's
    arrangement and it is kept verbatim. For the family's bookkeeping the
    block still counts as residual: `branch_norm` is the BatchNorm on the
    depthwise branch (zeroed at init so the spatial mix starts as an exact
    identity and the block is then a pure per-position channel mix), and
    DropPath sits on that branch immediately before the add. Resolution and
    width are unchanged, so it is always residual.
    """

    def __init__(self, dim: int, kernel: int = 7, drop_path: float = 0.0) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel, padding=kernel // 2, groups=dim, bias=False)
        self.norm1 = nn.BatchNorm2d(dim)
        self.pw = nn.Conv2d(dim, dim, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(dim)
        self.act = nn.GELU()
        self.residual = True
        self.drop_path = DropPath(drop_path)
        nn.init.zeros_(self.branch_norm.weight)

    @property
    def drop_path_rate(self) -> float:
        return self.drop_path.p

    @property
    def branch_norm(self) -> nn.Module:
        return self.norm1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop_path(self.norm1(self.act(self.dw(x)))) + x
        return self.norm2(self.act(self.pw(x)))

    def extra_repr(self) -> str:
        return f"residual={self.residual}, drop_path={self.drop_path_rate:g}"
