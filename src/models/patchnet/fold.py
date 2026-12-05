"""fold / unfold: move a g x g grid of patches onto the channel axis, and back.

    fold(x, g):      [B, C, H, W] -> [B, C*g*g, H/g, W/g]
    unfold(x, g, C): the exact inverse

Pure reshape and permute -- nothing is discarded, nothing is interpolated, and
N*P**2 == H*W exactly. At g == 1 fold is the identity: the input object is
returned, no reshape and no permute.

=== CHANNEL-MAJOR, AND WHY IT MATTERS ===

Output channel index is  ch*N + patch_index  with N = g*g. So channels
[k*N : (k+1)*N] are feature k across ALL N patches -- feature-major blocks of
patches, not patch-major blocks of features.

That ordering is the whole point. A grouped 1x1 with groups = C on the folded
tensor gives each group exactly one feature's N patch values, so each group is
an N -> N mix of a single feature over the patch lattice: one learned filter
over the lattice per feature. Patch-major ordering would instead hand each
group a subset of patches with all features inside, which partitions the patch
set and cannot express a lattice filter at all.

With groups = 1 the same 1x1 is a dense (N*a) -> (N*b) channel mix evaluated at
R**2/N positions rather than R**2: identical parameter count and identical
effective width to the unfolded equivalent, N times less compute.
"""

from __future__ import annotations

import torch


def fold(x: torch.Tensor, g: int) -> torch.Tensor:
    """[B, C, H, W] -> [B, C*g*g, H/g, W/g], channel-major."""
    if g == 1:
        return x
    b, c, h, w = x.shape
    if h % g or w % g:
        raise ValueError(f"grid {g} does not divide {h}x{w}; fold would not be lossless")
    ph, pw = h // g, w // g
    x = x.reshape(b, c, g, ph, g, pw).permute(0, 1, 2, 4, 3, 5).contiguous()
    return x.reshape(b, c * g * g, ph, pw)


def unfold(x: torch.Tensor, g: int, c: int) -> torch.Tensor:
    """Exact inverse of fold: [B, C*g*g, H/g, W/g] -> [B, C, H, W]."""
    if g == 1:
        return x
    b, cf, ph, pw = x.shape
    if cf != c * g * g:
        raise ValueError(f"unfold expects {c * g * g} channels for c={c}, g={g}; got {cf}")
    x = x.reshape(b, c, g, g, ph, pw).permute(0, 1, 2, 4, 3, 5).contiguous()
    return x.reshape(b, c, g * ph, g * pw)
