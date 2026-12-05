"""PatchNet: one class, a small op-list DSL for baseline and experimental configs.

=== THE EQUIVALENCE EVERYTHING RESTS ON ===

fold(x, g) puts a g x g grid of N = g*g patches onto the channel axis:
[B, C, H, W] -> [B, N*C, H/g, W/g]. Pure reshape, N*P**2 == H*W.

A 1x1 conv with groups=1 on the folded tensor IS a dense (N*a) -> (N*b) channel
mix, evaluated at R**2/N positions instead of R**2. Same parameters as the
unfolded equivalent, same effective width N*c, N times less compute.

    more patches   -> effective width ~N, compute ~N,     params ~N**2
    more channels  -> effective width ~c, compute ~c**2,  params ~c**2

Patches are therefore the cheap width dimension -- but only while c stays
small, because the parameter term is N**2 * a * b. The four original configs
hold c at 8 through the lattice section for exactly that reason.

=== THE N**2 -> N COLLAPSE (mix="circulant" / "lowrank") ===

The N**2 law is a property of the DENSE parameterisation, where the N x N
patch matrix is free and position-specific. Constraining it to be circulant
(Yu et al., BMVC 2021; latticemix.py) makes the weight depend only on the
lattice offset between two patches: shift-equivariant on the lattice, and
params = N * a * b / groups -- linear in N. That removes the constraint that
forced c to 8, which is what purefold_c16 spends. "lowrank" (Elsayed et al.,
ICML 2020) is the rank-k interpolation between the two. The `_c`, `_lr4` and
`_c16` configs below are the original lattice models with only the mix
parameterisation changed, so each pair is a controlled comparison.

=== CASHING OUT ===

Effective width exists ONLY while folded. Unfolding collapses N*c back to c, so
whatever the lattice built has to be spent somewhere before it evaporates. The
two lattice models differ in precisely where:

    purefold   never unfolds at the end: the head reads the folded tensor, so
               the 392-wide state goes straight into the classifier.
    cashout*   fold once and never unfold ('cashout'), turning effective width
               into real channels, then run a conventional dense-conv tail on
               them.

=== THE DSL ===

`ops` threads (channels, resolution) through a tuple of tuples:

    ('lattice', grid, cpp_out, lattice_groups[, mix, rank, mix_kernel,
                                            shared_spatial, patch_affine])
                                                 LatticeStage; resolution unchanged.
                                                 Trailing fields optional, defaults
                                                 ("dense", 1, None, False, False), so
                                                 every old 4-field op parses unchanged.
    ('cashout', grid)                            fold and DO NOT unfold;
                                                 channels *= grid**2, res //= grid;
                                                 zero parameters
    ('conv', out)                                ConvBlock (dense 3x3, BN, ReLU)
    ('conv_ln', out)                             ConvBlock with GroupNorm(1)+GELU (diagnostic)
    ('sep', out)                                 SepBlock (depthwise-separable)
    ('sep_bn', out)                              SepBlock with BatchNorm+ReLU (diagnostic)
    ('pool',)                                    MaxBlurPool, res //= 2
    ('patchstem', dim, patch)                    ConvMixer stem: conv k=s=patch, GELU,
                                                 BN; res //= patch
    ('convmixer', dim, kernel)                   ConvMixerBlock; resolution unchanged

`head` is ('gap',) or ('foldpool', grid).

Everything is validated in __init__, not on first forward, and every error names
the offending op index.

=== RESIDUALS ===

Every lattice stage and every conv/sep block takes a residual when its input and
output channel counts match. Ungated: it fires on shape alone. Which ops
actually carry one:

    purefold   ops 2, 4, 6      (8->8, 8->8, 8->8)         3 of 4 lattice stages
    cashout4   ops 2, 4         (8->8 lattice, 128->128 conv after cashout 4)
    cashout2   op 2             (8->8 lattice)
    conv_base  none             (24, 48, 64, 80: every block widens)

purefold is the reason the rule exists: twelve convolutions, 8 channels wide,
nothing else holding the gradient together.

=== INITIALISATION ===

_init_weights is applied explicitly rather than trusting PyTorch's defaults:
Kaiming fan_out on Conv2d, trunc_normal(0.02) on Linear, unit norms elsewhere.
Then every RESIDUAL block's branch-final norm has its weight zeroed, so each
residual op starts as an exact identity and grows its branch during training
(ReZero / Fixup). Only residual blocks -- zeroing a non-residual block's final
norm would make it emit nothing at all. The stem and the head are never zeroed.

=== STOCHASTIC DEPTH ===

`drop_path_rate` puts a per-sample DropPath (droppath.py) on every residual
branch, immediately before the add, and nowhere else. Rates rise LINEARLY with
depth over the residual-carrying blocks only: with k of them, the i-th gets
drop_path_rate * (i + 1) / k, so every residual block gets a non-zero rate and the last
carries the full rate. Shallow blocks are load-bearing for everything above
them; deep ones are the ones that can afford to be individually dispensable.

It adds no parameters and is an exact identity in eval, so it changes nothing
about the cost table or a checkpoint's contents.
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from timm.models import register_model
except ImportError:  # pragma: no cover
    from utility.registry import register_model

from .blocks import ConvBlock, ConvMixerBlock, PatchStem, SepBlock
from .blurpool import MaxBlurPool
from .head import FoldedHead, GapHead
from .stage import LatticeStage

IMG = 224


class Cashout(nn.Module):
    """fold(grid) with no matching unfold: effective width becomes real channels.

    [B, C, R, R] -> [B, C*grid**2, R/grid, R/grid], zero parameters.

    This is `fold`, NOT nn.PixelUnshuffle, and the difference is the point.
    PixelUnshuffle groups each local grid x grid block of pixels into channels,
    so each output channel carries one phase of a local neighbourhood.
    fold splits the image into grid x grid PATCHES, so each output channel
    carries one patch position sampled across the whole image -- the same
    lattice the LatticeStages above it have been mixing over. Handing the tail
    anything else would break the continuity of the mechanism.
    """

    def __init__(self, grid: int, channels_in: int) -> None:
        super().__init__()
        self.grid = grid
        self.channels_in = channels_in

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from .fold import fold
        return fold(x, self.grid)

    def extra_repr(self) -> str:
        return (f"grid={self.grid}, channels {self.channels_in}->"
                f"{self.channels_in * self.grid * self.grid}")


OPS: dict[str, tuple[tuple, ...]] = {
    # Pure lattice front to back. c is 8 from the stem onward and never grows;
    # all the width is in the patch lattice, and the head reads it folded.
    # Ladder 224, 224 -> 112 -> 56 -> 28. Head sees 49 patches of 4x4 at
    # resolution 28 -> 392 features.
    "purefold": (
        ("lattice", 8, 8, 1),
        ("pool",),
        ("lattice", 8, 8, 8),
        ("pool",),
        ("lattice", 7, 8, 8),
        ("pool",),
        ("lattice", 7, 8, 8),
    ),
    # Cash out high and late: 8 channels at 112 become 128 channels at 28 for
    # free, then a conventional dense tail runs on them.
    "cashout4": (
        ("lattice", 8, 8, 1),
        ("pool",),
        ("lattice", 8, 8, 8),
        ("cashout", 4),
        ("conv", 128),
        ("pool",),
        ("conv", 192),
    ),
    # Cash out earlier and lower: 8 at 112 -> 32 at 56. The conventional part is
    # longer and more ordinary in shape, at matched total cost.
    "cashout2": (
        ("lattice", 8, 8, 1),
        ("pool",),
        ("lattice", 8, 8, 8),
        ("cashout", 2),
        ("conv", 64),
        ("pool",),
        ("conv", 128),
        ("pool",),
        ("conv", 160),
    ),
    # The yardstick: no folding anywhere.
    "conv_base": (
        ("conv", 24),
        ("pool",),
        ("conv", 48),
        ("pool",),
        ("conv", 64),
        ("pool",),
        ("conv", 80),
    ),

    # Capacity control for conv_lattice (revision, 2026-12): the same four dense
    # 3x3 stages, every width raised by 4-8% so the model has conv_lattice's
    # parameter count without the lattice stage: 96,851 against 96,858 at two
    # classes (+18 at seven, +38 at eleven). If conv_lattice beats this, the gain
    # is not the 11.5k extra parameters.
    "conv_base_wide": (
        ("conv", 25),
        ("pool",),
        ("conv", 52),
        ("pool",),
        ("conv", 68),
        ("pool",),
        ("conv", 85),
    ),

    # ---- circulant / lowrank variants: same grids, same channels, only the
    # ---- lattice mix parameterisation changes (design/literature-review.md).

    # purefold with every lattice mix circulant. The stem keeps groups=1, so it
    # is full CCS: channels AND lattice, all circulant. Params collapse from
    # 191k to ~25k because the N**2 term is gone.
    "purefold_c": (
        ("lattice", 8, 8, 1, "circulant"),
        ("pool",),
        ("lattice", 8, 8, 8, "circulant"),
        ("pool",),
        ("lattice", 7, 8, 8, "circulant"),
        ("pool",),
        ("lattice", 7, 8, 8, "circulant"),
    ),
    # cashout4 with circulant lattice ops; the dense tail is untouched.
    "cashout4_c": (
        ("lattice", 8, 8, 1, "circulant"),
        ("pool",),
        ("lattice", 8, 8, 8, "circulant"),
        ("cashout", 4),
        ("conv", 128),
        ("pool",),
        ("conv", 192),
    ),
    # cashout2 with circulant lattice ops; the dense tail is untouched.
    "cashout2_c": (
        ("lattice", 8, 8, 1, "circulant"),
        ("pool",),
        ("lattice", 8, 8, 8, "circulant"),
        ("cashout", 2),
        ("conv", 64),
        ("pool",),
        ("conv", 128),
        ("pool",),
        ("conv", 160),
    ),
    # purefold with rank-4 low-rank local connectivity: 4 circulant bases and
    # a learned per-patch mixing weight. Between purefold (rank N) and
    # purefold_c (rank 1); the data picks the operating point.
    "purefold_lr4": (
        ("lattice", 8, 8, 1, "lowrank", 4),
        ("pool",),
        ("lattice", 8, 8, 8, "lowrank", 4),
        ("pool",),
        ("lattice", 7, 8, 8, "lowrank", 4),
        ("pool",),
        ("lattice", 7, 8, 8, "lowrank", 4),
    ),
    # The freed budget spent: circulant, cpp 3->16->16->16->16 instead of 8,
    # same grids. Head reads 49*16 = 784 features. Under the dense rule the
    # stem alone would be 16*3*64**2 = 197k and each 16-feature stage
    # 16*49**2 = 38k; this config is only affordable because the N**2 law is
    # gone (stem 3k, stages 0.8k).
    # purefold_c32: the capacity-matched circulant arm. purefold_c lands at 25k
    # params, a third of conv_base, so a loss there could be capacity rather
    # than the operator. At c=32 the depthwise and the trailing feature-mix 1x1
    # dominate the count and it lands near conv_base's 85k. Under the old dense
    # rule the stem alone would have been 3*32*64^2 = 393k.
    "purefold_c32": (
        ("lattice", 8, 32, 1, "circulant"),
        ("pool",),
        ("lattice", 8, 32, 32, "circulant"),
        ("pool",),
        ("lattice", 7, 32, 32, "circulant"),
        ("pool",),
        ("lattice", 7, 32, 32, "circulant"),
    ),
    "purefold_c16": (
        ("lattice", 8, 16, 1, "circulant"),
        ("pool",),
        ("lattice", 8, 16, 16, "circulant"),
        ("pool",),
        ("lattice", 7, 16, 16, "circulant"),
        ("pool",),
        ("lattice", 7, 16, 16, "circulant"),
    ),
    # Literature rec 4 (MedMNIST+: 128->224 rarely pays for end-to-end CNNs):
    # NO lattice op at 224. Stage 1 is a plain conv like conv_base; the
    # lattice lives at 112 only, then an ordinary separable ladder (grid 1).
    "fold112_c": (
        ("conv", 16),
        ("pool",),
        ("lattice", 8, 16, 16, "circulant"),
        ("lattice", 8, 16, 16, "circulant"),
        ("pool",),
        ("lattice", 1, 32, 1),
        ("pool",),
        ("lattice", 1, 64, 1),
    ),
    # CoAtNet ordering -- convolution early/high-res, relaxed mixing late/
    # low-res -- the INVERSE of purefold. Both lattice ops at 28 with grid 7
    # (49 patches of 4px). 64 channels at grid 7 would be 64*49**2 = 154k per
    # op under the dense rule; circulant makes it 64*49 = 3.1k.
    "latefold_c": (
        ("conv", 24),
        ("pool",),
        ("conv", 48),
        ("pool",),
        ("conv", 64),
        ("pool",),
        ("lattice", 7, 64, 64, "circulant"),
        ("lattice", 7, 64, 64, "circulant"),
    ),
    # latefold_d: the CONTROL for latefold_c. Identical in every respect --
    # same stages, same grid, same channels, same parameter count, same compute
    # -- except the lattice wraps at the border in _c and zero-pads in _d.
    # Unfolded, both are a depthwise 7x7 convolution with dilation 4 on the
    # 28x28 map; the wraparound is the only thing the fold adds over a standard
    # dilated depthwise conv. If _d ties _c, the contribution is the PLACEMENT
    # (CoAtNet's rule at 135k params from scratch) and the fold is notation.
    "latefold_d": (
        ("conv", 24),
        ("pool",),
        ("conv", 48),
        ("pool",),
        ("conv", 64),
        ("pool",),
        ("lattice", 7, 64, 64, "dilated"),
        ("lattice", 7, 64, 64, "dilated"),
    ),
    # ---- the publication ladder: each step changes exactly one thing ----------
    # conv_base  -> latelocal   : +2 stages at 28, ordinary depthwise-separable (local 3x3)
    # latelocal  -> latefold_ds : the spatial mix becomes a 7x7 dilated-4 lattice, zero-padded
    # latefold_ds-> latefold_cs : the lattice wraps at the border (circulant) instead of zero-pad
    # All three late models have shared_spatial=True: one 3x3 kernel and one norm
    # affine per feature, shared by every patch. latefold_c/_d (above) are the
    # earlier versions with per-patch kernels and affines; kept for the ablation.
    "latelocal": (
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("sep", 64), ("sep", 64),
    ),
    "latefold_ds": (
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("lattice", 7, 64, 64, "dilated", 1, None, True),
        ("lattice", 7, 64, 64, "dilated", 1, None, True),
    ),
    "latefold_cs": (
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("lattice", 7, 64, 64, "circulant", 1, None, True),
        ("lattice", 7, 64, 64, "circulant", 1, None, True),
    ),
    # latefold_dp: latefold_ds + a per-(feature, patch) scale/shift in place of
    # the two per-feature norm affines (stage.PatchAffine). +24,576 params, no
    # per-patch kernels. The 135k per-patch model (latefold_c/_d) beat the 55k
    # shared one on every readable dataset; this asks whether that edge is
    # POSITION (this recovers it) or CAPACITY (this does nothing and only a
    # wider shared model recovers it). Zero-padded, since _ds beat _cs.
    "latefold_dp": (
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("lattice", 7, 64, 64, "dilated", 1, None, True, True),
        ("lattice", 7, 64, 64, "dilated", 1, None, True, True),
    ),
    # ---- conv_base + lattice: the lattice as the ONLY change --------------------
    # The ladder showed the lattice rung (latelocal -> latefold_ds) never hurt:
    # +0.008 derma, +0.018 breast, +0.002 pneumonia, 0.000 organs. What cost 0.055
    # on breast was the rung BEFORE it, which threw away conv_base's dense 64->80
    # BN/ReLU stage (46k params, over half the model) for two separable GN/Hardswish
    # blocks. These three keep conv_base intact and add shared, zero-padded,
    # shift-equivariant lattice mixing. The lattice stage's branch norm is
    # zero-initialised, so at step 0 each of these IS conv_base exactly.
    "conv_lattice": (                      # one stage at 80, after the dense stage
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("conv", 80),
        ("lattice", 7, 80, 80, "dilated", 1, None, True),
    ),
    # Follow-up arms isolate lattice kernel width and effective dilation at
    # the same post-dense 80-channel, 28x28 placement. The published model is
    # the 7x7, dilation-4 (grid-7) reference.
    "conv_lattice_k3_d4": (
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("conv", 80),
        ("lattice", 7, 80, 80, "dilated", 1, 3, True),
    ),
    "conv_lattice_k5_d4": (
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("conv", 80),
        ("lattice", 7, 80, 80, "dilated", 1, 5, True),
    ),
    "conv_lattice_k7_d2": (
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("conv", 80),
        ("lattice", 14, 80, 80, "dilated", 1, 7, True),
    ),
    "conv_lattice_k7_d1": (
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("conv", 80),
        ("lattice", 28, 80, 80, "dilated", 1, 7, True),
    ),
    # Additional placement arm: the same 7x7/dilation-4 stage after conv48,
    # on the 56x56 map. Width and resolution change together in this test.
    "conv_lattice_56": (
        ("conv", 24), ("pool",), ("conv", 48), ("pool",),
        ("lattice", 14, 48, 48, "dilated", 1, 7, True),
        ("conv", 64), ("pool",), ("conv", 80),
    ),
    # Backbone norm/activation diagnostic: conv_base and conv_lattice with
    # GroupNorm(1)+GELU in the four dense stages instead of BatchNorm+ReLU.
    # Same layers, same parameter counts; the lattice stage is unchanged, so
    # conv_lattice_ln - conv_base_ln is still exactly the published stage.
    "conv_base_ln": (
        ("conv_ln", 24), ("pool",), ("conv_ln", 48), ("pool",), ("conv_ln", 64), ("pool",),
        ("conv_ln", 80),
    ),
    "conv_lattice_ln": (
        ("conv_ln", 24), ("pool",), ("conv_ln", 48), ("pool",), ("conv_ln", 64), ("pool",),
        ("conv_ln", 80),
        ("lattice", 7, 80, 80, "dilated", 1, None, True),
    ),
    "conv_lattice_pre": (                  # one stage at 64, before the dense stage
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("lattice", 7, 64, 64, "dilated", 1, None, True),
        ("conv", 80),
    ),
    "conv_lattice2": (                     # two stages at 80: is one enough?
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("conv", 80),
        ("lattice", 7, 80, 80, "dilated", 1, None, True),
        ("lattice", 7, 80, 80, "dilated", 1, None, True),
    ),
    # ---- diagnostic: was the breast collapse the layer type or the norm/act? ---
    # latelocal with BatchNorm+ReLU inside the separable blocks. Same layers,
    # same params as latelocal (BN and GN(1) both carry one affine per channel).
    "latelocal_bn": (
        ("conv", 24), ("pool",), ("conv", 48), ("pool",), ("conv", 64), ("pool",),
        ("sep_bn", 64), ("sep_bn", 64),
    ),
    # ConvMixer-style second baseline near the purefold budget (Trockman &
    # Kolter): patch-7 stem to 128 channels at 32x32, eight blocks at constant
    # resolution. Shared depthwise spatial mixing, no lattice. ~205k params.
    "convmixer": (
        ("patchstem", 128, 7),
        ("convmixer", 128, 7),
        ("convmixer", 128, 7),
        ("convmixer", 128, 7),
        ("convmixer", 128, 7),
        ("convmixer", 128, 7),
        ("convmixer", 128, 7),
        ("convmixer", 128, 7),
        ("convmixer", 128, 7),
    ),
}

HEADS: dict[str, tuple] = {
    "purefold": ("foldpool", 7),
    "cashout4": ("gap",),
    "cashout2": ("gap",),
    "conv_base": ("gap",),
    "conv_base_wide": ("gap",),
    "purefold_c": ("foldpool", 7),
    "cashout4_c": ("gap",),
    "cashout2_c": ("gap",),
    "purefold_lr4": ("foldpool", 7),
    "purefold_c16": ("foldpool", 7),
    "purefold_c32": ("foldpool", 7),
    "fold112_c": ("gap",),
    "latefold_c": ("gap",),
    "latefold_d": ("gap",),
    "latelocal": ("gap",),
    "latefold_ds": ("gap",),
    "latefold_cs": ("gap",),
    "latefold_dp": ("gap",),
    "conv_lattice": ("gap",),
    "conv_lattice_k3_d4": ("gap",),
    "conv_lattice_k5_d4": ("gap",),
    "conv_lattice_k7_d2": ("gap",),
    "conv_lattice_k7_d1": ("gap",),
    "conv_lattice_56": ("gap",),
    "conv_base_ln": ("gap",),
    "conv_lattice_ln": ("gap",),
    "conv_lattice_pre": ("gap",),
    "conv_lattice2": ("gap",),
    "latelocal_bn": ("gap",),
    "convmixer": ("gap",),
}

ALL_NAMES = ("conv_base", "conv_base_wide", "purefold", "purefold_c", "purefold_lr4", "purefold_c16", "purefold_c32",
             "cashout4", "cashout4_c", "cashout2", "cashout2_c",
             "fold112_c", "latefold_c", "latefold_d", "latelocal", "latefold_ds", "latefold_cs", "latefold_dp",
             "conv_lattice", "conv_lattice_k3_d4", "conv_lattice_k5_d4",
             "conv_lattice_k7_d2", "conv_lattice_k7_d1", "conv_lattice_56",
             "conv_lattice_pre", "conv_lattice2", "latelocal_bn",
             "conv_base_ln", "conv_lattice_ln", "convmixer")
assert set(ALL_NAMES) == set(OPS) == set(HEADS)


def _init_weights(m: nn.Module) -> None:
    """Explicit init. Residual zeroing is applied afterwards, by PatchNet."""
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.GroupNorm, nn.BatchNorm2d, nn.LayerNorm)):
        if m.weight is not None:
            nn.init.ones_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class PatchNet(nn.Module):
    def __init__(self, num_classes: int, ops, head, in_channels: int = 3,
                 img_size: int = IMG, dropout: float = 0.2,
                 drop_path_rate: float = 0.0) -> None:
        super().__init__()
        ops = tuple(tuple(op) for op in ops)
        if not ops:
            raise ValueError("ops is empty")
        drop_path_rate = 0.0 if drop_path_rate is None else float(drop_path_rate)
        if not 0.0 <= drop_path_rate < 1.0:
            raise ValueError(f"drop_path_rate {drop_path_rate} must be in [0, 1)")
        self.drop_path_rate = drop_path_rate
        head = tuple(head)
        self.img_size = img_size
        self.ops = ops
        self.head_spec = head

        blocks: list[nn.Module] = []
        ladder: list[str] = []
        widths: list[tuple[int, int, int]] = []   # (op index, grid, effective width)
        c, res = in_channels, img_size
        ladder.append(f"{res}/{c}c")

        for i, op in enumerate(ops):
            kind = op[0]

            if kind == "lattice":
                if not 4 <= len(op) <= 9:
                    raise ValueError(f"op {i}: ('lattice', grid, cpp_out, lattice_groups"
                                     f"[, mix, rank, mix_kernel, shared_spatial, patch_affine]) takes 4-9 fields, got {len(op)}")
                _, grid, cpp_out, lg = op[:4]
                extra = tuple(op[4:])
                mix, rank, mix_kernel, shared, paff = extra + ("dense", 1, None, False, False)[len(extra):]
                if grid < 1:
                    raise ValueError(f"op {i}: grid {grid} must be >= 1")
                if res % grid:
                    raise ValueError(f"op {i}: lattice grid {grid} does not divide "
                                     f"resolution {res}")
                if lg < 1 or c % lg or cpp_out % lg:
                    raise ValueError(f"op {i}: lattice_groups {lg} must be >= 1 and divide "
                                     f"both cpp_in {c} and cpp_out {cpp_out}")
                blocks.append(LatticeStage(grid, c, cpp_out, lattice_groups=lg,
                                           mix=mix, rank=rank, mix_kernel=mix_kernel,
                                           shared_spatial=shared, patch_affine=paff))
                c = cpp_out
                widths.append((i, grid, grid * grid * cpp_out))
                ladder.append(f"{res}/{c}c(g{grid})")

            elif kind == "cashout":
                if len(op) != 2:
                    raise ValueError(f"op {i}: ('cashout', grid) takes 2 fields, got {len(op)}")
                _, grid = op
                if grid < 1:
                    raise ValueError(f"op {i}: grid {grid} must be >= 1")
                if res % grid:
                    raise ValueError(f"op {i}: cashout grid {grid} does not divide "
                                     f"resolution {res}")
                blocks.append(Cashout(grid, c))
                c *= grid * grid
                res //= grid
                ladder.append(f"{res}/{c}c(cash{grid})")

            elif kind in ("conv", "conv_ln", "sep", "sep_bn"):
                if len(op) != 2:
                    raise ValueError(f"op {i}: ('{kind}', out) takes 2 fields, got {len(op)}")
                _, out = op
                if out < 1:
                    raise ValueError(f"op {i}: out channels {out} must be >= 1")
                blocks.append(ConvBlock(c, out, ln=(kind == "conv_ln")) if kind in ("conv", "conv_ln")
                              else SepBlock(c, out, bn=(kind == "sep_bn")))
                c = out
                ladder.append(f"{res}/{c}c")

            elif kind == "pool":
                if len(op) != 1:
                    raise ValueError(f"op {i}: ('pool',) takes 1 field, got {len(op)}")
                if res % 2:
                    raise ValueError(f"op {i}: resolution {res} is odd, cannot pool")
                blocks.append(MaxBlurPool(c))
                res //= 2
                ladder.append(f"{res}/{c}c")

            elif kind == "patchstem":
                if len(op) != 3:
                    raise ValueError(f"op {i}: ('patchstem', dim, patch) takes 3 fields, "
                                     f"got {len(op)}")
                _, dim, patch = op
                if dim < 1 or patch < 1:
                    raise ValueError(f"op {i}: dim {dim} and patch {patch} must be >= 1")
                if res % patch:
                    raise ValueError(f"op {i}: patch {patch} does not divide resolution {res}")
                blocks.append(PatchStem(c, dim, patch))
                c = dim
                res //= patch
                ladder.append(f"{res}/{c}c(p{patch})")

            elif kind == "convmixer":
                if len(op) != 3:
                    raise ValueError(f"op {i}: ('convmixer', dim, kernel) takes 3 fields, "
                                     f"got {len(op)}")
                _, dim, kernel = op
                if dim != c:
                    raise ValueError(f"op {i}: convmixer dim {dim} must equal the current "
                                     f"width {c}; the block is always residual")
                if kernel < 1 or kernel % 2 == 0:
                    raise ValueError(f"op {i}: convmixer kernel {kernel} must be odd and >= 1")
                blocks.append(ConvMixerBlock(dim, kernel))
                ladder.append(f"{res}/{c}c")

            else:
                raise ValueError(f"op {i}: unknown op {kind!r}; expected one of "
                                 "lattice, cashout, conv, conv_ln, sep, pool, patchstem, convmixer")

        self.blocks = nn.Sequential(*blocks)
        self.out_channels = c
        self.out_res = res
        self.effective_widths = tuple(widths)
        self.ladder = " -> ".join(ladder)

        if head[0] == "gap":
            if len(head) != 1:
                raise ValueError(f"head ('gap',) takes 1 field, got {len(head)}")
            self.head: nn.Module = GapHead(c, num_classes, dropout=dropout)
        elif head[0] == "foldpool":
            if len(head) != 2:
                raise ValueError(f"head ('foldpool', grid) takes 2 fields, got {len(head)}")
            hg = head[1]
            if hg < 1 or res % hg:
                raise ValueError(f"head: foldpool grid {hg} does not divide final "
                                 f"resolution {res}")
            self.head = FoldedHead(c, hg, num_classes, dropout=dropout)
        else:
            raise ValueError(f"head: unknown head {head[0]!r}; expected 'gap' or 'foldpool'")

        # Generic init first, then re-zero the residual branches: the sweep
        # above would otherwise reset them to 1.
        self.apply(_init_weights)
        self.residual_ops = tuple(
            i for i, b in enumerate(self.blocks) if getattr(b, "residual", False))
        for b in self.blocks:
            if getattr(b, "residual", False):
                nn.init.zeros_(getattr(b, "branch_scale", b.branch_norm).weight)

        # Linear stochastic-depth ramp over the residual blocks only. The
        # blocks were built at rate 0; the schedule needs k, which is not known
        # until every block exists.
        k = len(self.residual_ops)
        for i, op_index in enumerate(self.residual_ops):
            self.blocks[op_index].drop_path.p = drop_path_rate * (i + 1) / k

    @property
    def n_residual(self) -> int:
        return len(self.residual_ops)

    @property
    def drop_path_rates(self) -> tuple[tuple[int, float], ...]:
        """(op index, assigned rate) for every residual-carrying block, in depth order."""
        return tuple((i, self.blocks[i].drop_path_rate) for i in self.residual_ops)

    @property
    def head_features(self) -> int:
        return self.head.in_features

    def get_classifier(self) -> nn.Module:
        return self.head.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.img_size, self.img_size):
            raise ValueError(f"built for {self.img_size}, got {tuple(x.shape[-2:])}")
        return self.head(self.blocks(x))


# ---------------------------------------------------------------- registry ---

_PASSTHROUGH = {"in_channels", "img_size", "dropout", "drop_path_rate"}


def build(name: str, num_classes: int, **kwargs) -> PatchNet:
    if name not in OPS:
        raise ValueError(f"unknown config {name!r}; have {sorted(OPS)}")
    extra = {k: v for k, v in kwargs.items() if k in _PASSTHROUGH}
    return PatchNet(num_classes, OPS[name], HEADS[name], **extra)


def _factory(name):
    def f(pretrained=False, num_classes=2, drop_rate=None, drop_path_rate=None, **kwargs):
        """timm entrypoint. drop_rate -> head dropout, drop_path_rate -> stochastic
        depth; every other timm kwarg is swallowed by build()'s _PASSTHROUGH filter.
        Both arrive as None (or drop_rate as 0.0) when the driver's flag is unset,
        and then the model's own default head dropout stands -- unchanged from
        before, so the runs already measured are still reproducible."""
        if pretrained:
            raise ValueError(f"{name} has no pretrained weights")
        if drop_rate:
            kwargs["dropout"] = float(drop_rate)
        kwargs["drop_path_rate"] = 0.0 if drop_path_rate is None else float(drop_path_rate)
        return build(name, num_classes, **kwargs)
    f.__name__ = name
    return f


for _name in ALL_NAMES:
    globals()[_name] = register_model(_factory(_name))
