"""LatticeStage: one depthwise-separable block evaluated on the folded tensor.

    fold(grid)
    depthwise kxk over the folded channels -> GroupNorm(1) -> Hardswish
    pointwise 1x1, groups = lattice_groups -> GroupNorm(1) -> Hardswish
    unfold(grid)
    if lattice_groups > 1:
        plain 1x1 cpp_out -> cpp_out on the UNFOLDED tensor -> GroupNorm(1) -> Hardswish
    + identity, when cpp_in == cpp_out

=== THE RESIDUAL ===

It fires exactly when cpp_in == cpp_out, ungated. purefold is four stages of
three convolutions each -- twelve layers, 8 channels wide, no other
conditioning aid -- which is the textbook case for a stack that will not train
without skips. Its last three stages are all 8 -> 8, so the residual is free
there and only the 3 -> 8 stem goes without.

The identity is the stage INPUT, taken before the fold, and is added after the
final unfold and after the trailing feature-mix if there is one. So the whole
folded excursion is the residual branch: fold, mix, unfold, mix features, add.

`branch_norm` is the branch's last normalisation -- norm3 when the feature mix
is present, norm2 otherwise -- and is zero-initialised on residual stages so the
stage starts as an exact identity and grows its branch during training
(ReZero / Fixup). Hardswish(0) == 0, so a zeroed norm gives a zero branch.

A residual stage also carries a DropPath on the branch, immediately before the
add (see droppath.py); a non-residual stage does not.

=== THE TWO POINTWISES ===

lattice_groups == 1: the folded 1x1 is a dense (N*cpp_in) -> (N*cpp_out) mix.
Every feature of every patch meets every other. Full effective width N*cpp_out,
paid for with N**2 * cpp_in * cpp_out parameters.

lattice_groups == cpp: with channel-major folding each group holds one feature
across all N patches, so the grouped 1x1 is one learned N -> N filter over the
patch lattice per feature. Parameters drop by a factor of cpp, and the stage
becomes "per-feature spatial filtering on the patch lattice".

That grouping severs feature mixing completely -- feature i never meets feature
j, at any patch, ever. A stack of such stages could not compose features at all
after the stem. The trailing unfolded 1x1 is what repairs this, and it is why
it is NOT optional whenever lattice_groups > 1. It costs cpp_out**2 parameters
and cpp_out**2 * R**2 MACs, which against the lattice term is nothing.

It runs unfolded on purpose: mixing features is a per-position operation and
has no business seeing the patch axis.

GroupNorm(1, .) is layer norm over the folded tensor -- one divisor shared by
every patch, so patches stay comparable. At grid == 1 the whole thing
degenerates to an ordinary depthwise-separable block.

=== THE MIX PARAMETERISATION (mix / rank / mix_kernel) ===

The folded pointwise is a LatticeMix (latticemix.py). `mix` selects how the
N x N patch matrix is parameterised:

    "dense"      the position-specific 1x1 described above; N**2 params per
                 feature pair. Default, so every old config is unchanged.
    "circulant"  weight depends only on the lattice OFFSET between two patches
                 (Yu et al., BMVC 2021): shift-equivariant on the lattice,
                 N params per feature pair. `mix_kernel` (default grid) is
                 the circulant's footprint; smaller is local-on-lattice.
    "lowrank"    `rank` circulant bases with a learned per-patch mixing
                 weight (Elsayed et al., ICML 2020) -- the interpolation
                 between the two.

Everything else in the stage -- depthwise, norms, Hardswish, trailing
feature-mix, residual, DropPath, branch-norm zeroing -- is identical across
modes. The circulant/lowrank kernels are near-identity at init (see
latticemix.py); that is the mixing WEIGHT starting as identity, a separate
thing from the branch norm being zeroed.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .droppath import DropPath
from .fold import fold, unfold
from .latticemix import LatticeMix


class PatchAffine(nn.Module):
    """One learned scale and shift per (feature, patch), shared by the pixels
    inside the patch. weight/bias are [C, g, g]. At grid 7, c 64: 3,136 each.

    This is exactly the per-patch part of the ORIGINAL stage's GroupNorm affines
    (shared_spatial=False), isolated. Adding it to a shared stage tests whether
    the 135k model's edge over the 55k one is *position* -- a learned map of
    where things are, which centred medical images may reward -- or capacity.
    It breaks lattice shift-equivariance by construction; preflight asserts so.
    """

    def __init__(self, channels: int, grid: int) -> None:
        super().__init__()
        self.grid = grid
        self.weight = nn.Parameter(torch.ones(channels, grid, grid))
        self.bias = nn.Parameter(torch.zeros(channels, grid, grid))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        g = self.grid
        x = x.view(B, C, g, H // g, g, W // g)
        w = self.weight.view(1, C, g, 1, g, 1)
        b = self.bias.view(1, C, g, 1, g, 1)
        return (x * w + b).view(B, C, H, W)

    def extra_repr(self) -> str:
        return f"channels={self.weight.shape[0]}, grid={self.grid}"


class LatticeStage(nn.Module):
    def __init__(self, grid: int, cpp_in: int, cpp_out: int,
                 lattice_groups: int = 1, kernel: int = 3,
                 drop_path: float = 0.0, mix: str = "dense", rank: int = 1,
                 mix_kernel: int | None = None, shared_spatial: bool = False,
                 patch_affine: bool = False) -> None:
        super().__init__()
        if grid < 1:
            raise ValueError(f"grid {grid} must be >= 1")
        if lattice_groups < 1:
            raise ValueError(f"lattice_groups {lattice_groups} must be >= 1")
        if cpp_in % lattice_groups or cpp_out % lattice_groups:
            raise ValueError(
                f"lattice_groups {lattice_groups} must divide both cpp_in {cpp_in} "
                f"and cpp_out {cpp_out}")

        self.grid = grid
        self.cpp_in = cpp_in
        self.cpp_out = cpp_out
        self.lattice_groups = lattice_groups
        self.mix_mode = mix

        n = grid * grid
        c_in, c_out = n * cpp_in, n * cpp_out
        # The folded 1x1 is grouped over FOLDED channels. cpp_in is split
        # lattice_groups ways and each group carries its features' full patch
        # set, because folding is channel-major.
        # WHERE THE DEPTHWISE AND ITS NORMS LIVE DECIDES WHETHER THE STAGE IS
        # TRANSLATION-EQUIVARIANT, and it is not the lattice mix that decides it.
        #
        #   shared_spatial=False (original): depthwise and both GroupNorm affines
        #   run on the FOLDED tensor, grid^2*cpp channels. Every feature gets a
        #   separate 3x3 kernel per patch and a separate scale/shift per patch.
        #   At grid 7, cpp 64 that is 28,224 + 6,272 + 6,272 position-specific
        #   parameters against 3,136 in the circulant mix -- 85% of the stage.
        #   Making the mix circulant did not make the stage equivariant.
        #
        #   shared_spatial=True: depthwise and norms run on the UNFOLDED tensor,
        #   cpp channels. One kernel per feature shared by all patches, one
        #   affine per feature. Only the mix is folded. The stage is then
        #   equivariant to cyclic shifts (preflight asserts it), and at grid 7,
        #   cpp 64 it drops from 48,128 to ~8,200 parameters.
        #   patch_affine=True (only with shared_spatial): the two GroupNorms lose
        #   their per-feature affine and gain a per-(feature, patch) one instead
        #   (PatchAffine above). Everything else stays shared. This is the
        #   POSITION arm of the 135k-vs-55k question: it adds back only the
        #   per-patch scale/shift of the original stage, 12,544 params at
        #   grid 7 / c 64, and none of its per-patch kernels.
        if patch_affine and not shared_spatial:
            raise ValueError("patch_affine requires shared_spatial=True; the unshared "
                             "stage already has per-patch affines inside its folded norms")
        self.shared_spatial = shared_spatial
        self.patch_affine = patch_affine
        if shared_spatial:
            self.dw = nn.Conv2d(cpp_in, cpp_in, kernel, padding=kernel // 2, groups=cpp_in, bias=False)
            if patch_affine:
                self.norm1 = nn.Sequential(nn.GroupNorm(1, cpp_in, affine=False), PatchAffine(cpp_in, grid))
                self.norm2 = nn.Sequential(nn.GroupNorm(1, cpp_out, affine=False), PatchAffine(cpp_out, grid))
            else:
                self.norm1 = nn.GroupNorm(1, cpp_in)
                self.norm2 = nn.GroupNorm(1, cpp_out)
        else:
            self.dw = nn.Conv2d(c_in, c_in, kernel, padding=kernel // 2, groups=c_in, bias=False)
            self.norm1 = nn.GroupNorm(1, c_in)
            self.norm2 = nn.GroupNorm(1, c_out)
        self.pw = LatticeMix(grid, cpp_in, cpp_out, mode=mix, groups=lattice_groups,
                             rank=rank, kernel=mix_kernel)
        self.act = nn.Hardswish()

        if lattice_groups > 1:
            self.mix = nn.Conv2d(cpp_out, cpp_out, 1, bias=False)
            self.norm3 = nn.GroupNorm(1, cpp_out)
        else:
            self.mix = None
            self.norm3 = None

        # A plain attribute alias would register the norm a second time and
        # duplicate it in state_dict, so expose it as a property instead.
        self._branch_norm = "norm3" if self.norm3 is not None else "norm2"
        self.residual = cpp_in == cpp_out
        # Only a residual stage gets one: with no identity to fall back to,
        # dropping the branch would emit zeros.
        self.drop_path = DropPath(drop_path) if self.residual else None
        if self.residual:
            nn.init.zeros_(self.branch_scale.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.shared_spatial:
            out = self.act(self.norm1(self.dw(x)))          # unfolded: shared across patches
            out = fold(out, self.grid)
            out = self.pw(out)                               # the only folded operator
            out = unfold(out, self.grid, self.cpp_out)
            out = self.act(self.norm2(out))                  # unfolded: one affine per feature
        else:
            out = fold(x, self.grid)
            out = self.act(self.norm1(self.dw(out)))
            out = self.act(self.norm2(self.pw(out)))
            out = unfold(out, self.grid, self.cpp_out)
        if self.mix is not None:
            out = self.act(self.norm3(self.mix(out)))
        return self.drop_path(out) + x if self.residual else out

    @property
    def branch_norm(self) -> nn.Module:
        """The branch's last normalisation, whose output is added to the identity."""
        return getattr(self, self._branch_norm)

    @property
    def branch_scale(self) -> nn.Module:
        """The module holding the branch norm's `weight`: the norm itself, or the
        PatchAffine that replaces its affine when patch_affine=True."""
        bn = self.branch_norm
        return bn[1] if isinstance(bn, nn.Sequential) else bn

    @property
    def drop_path_rate(self) -> float:
        return self.drop_path.p if self.drop_path is not None else 0.0

    @property
    def effective_width(self) -> int:
        return self.grid * self.grid * self.cpp_out

    def extra_repr(self) -> str:
        return (f"grid={self.grid}, cpp {self.cpp_in}->{self.cpp_out}, "
                f"lattice_groups={self.lattice_groups}, mix={self.mix_mode}, "
                f"shared_spatial={self.shared_spatial}, patch_affine={self.patch_affine}, "
                f"effective_width={self.effective_width}, residual={self.residual}, "
                f"drop_path={self.drop_path_rate:g}")
