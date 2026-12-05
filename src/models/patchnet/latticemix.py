"""LatticeMix: the patch-lattice mixing operator, in three parameterisations.

Operates on the CHANNEL-MAJOR folded tensor of fold.py:

    [B, c_in*N, P, P] -> [B, c_out*N, P, P],   N = grid*grid
    channel index = feature*N + patch,  patch = row*grid + col

so channels [k*N : (k+1)*N] are feature k over all N patches, laid out
row-major on the g x g lattice. Everything below relies on that layout.

=== THE THREE MODES ===

"dense"     the original operator: a 1x1 conv over c_in*N -> c_out*N channels
            with `groups` groups. For each (in, out) feature pair it is a free
            N x N matrix over the patches, POSITION-SPECIFIC: the weight from
            patch 3 to patch 11 has nothing to do with the weight from patch 4
            to patch 12. No translation equivariance on the lattice, and
            params = c_out * c_in * N**2 / groups -- quadratic in N. Kept so
            old configs build byte-identically and so it can be ablated.

"circulant" Yu et al., BMVC 2021 ("Rethinking Token-Mixing MLP", CCS): the
            N x N matrix is constrained to depend only on the (row, col)
            OFFSET between the two patches, wrapping around -- a 2D circular
            convolution over the g x g lattice with a k x k kernel. Default
            k = g is the full circulant: every patch reaches every other, one
            weight per offset. k < g is a local-on-lattice mix and a legitimate
            knob. The op commutes with lattice shifts (roll the input lattice
            by (dr, dc) and the output rolls by the same), which is the
            property the whole change exists for. params =
            c_out * (c_in/groups) * k*k -- LINEAR in N when k = g.
            `groups` is ordinary conv grouping over FEATURES: groups=1 mixes
            every input feature into every output feature (channels AND
            lattice, full CCS); groups = c_in = c_out is one circulant per
            feature.

"lowrank"   Elsayed et al., ICML 2020 ("Revisiting Spatial Invariance with
            Low-Rank Local Connectivity") on the lattice: `rank` circulant
            basis kernels plus a per-patch mixing weight alpha[c_out, g, g,
            rank]. Output at patch p = sum_r alpha[:, p, r] * circulant_r(x)[p].
            rank=1 with alpha frozen at 1 is exactly "circulant"; rank=N can
            represent the dense matrix. alpha is NOT frozen -- the data
            chooses how much position-specificity it can afford. params =
            c_out * (c_in/groups) * k*k * rank  +  c_out * N * rank.

=== IMPLEMENTATION ===

    x: [B, c_in*N, P, P] -> view [B, c_in, g, g, P, P]
                         -> permute [B, P, P, c_in, g, g] -> reshape [B*P*P, c_in, g, g]
    circular pad the lattice dims by (k//2 leading, k-1-k//2 trailing)
    F.conv2d(weight [c_out(*rank), c_in/groups, k, k], groups, no bias, padding 0)
    (lowrank: view [B*P*P, c_out, rank, g, g], einsum with alpha over rank)
    reshape [B, P, P, c_out, g, g] -> permute [B, c_out, g, g, P, P] -> [B, c_out*N, P, P]

Weights are raw nn.Parameters driven through F.conv2d, not nn.Conv2d
submodules, on purpose: PatchNet._init_weights sweeps every nn.Conv2d with
kaiming and would overwrite the identity init below. The parameter is called
`weight` in every mode so a dense LatticeMix has the same state_dict key
(`pw.weight`) the old nn.Conv2d pointwise had; `.mix_kernel` is an alias.

=== INIT (gMLP, "Pay Attention to MLPs": near-identity mixing weight) ===

For circulant and lowrank with c_in == c_out the op starts as the identity
mix: the centre tap of the kernel for each diagonal in/out feature pair is 1,
everything else 0, plus small Gaussian noise. lowrank additionally sets
alpha[..., 0] = 1, alpha[..., 1:] = 0 (plus the same noise). For c_in != c_out
(the stem) the kernel is kaiming fan_out.

This is a DIFFERENT thing from the ReZero branch-norm zeroing already in
LatticeStage. ReZero scales the whole residual branch to zero, so the stage is
an identity at step 0 whatever the mixing weight is. The near-identity init
here makes the mixing weight ITSELF start as identity, so once the branch
turns on its gradient is well conditioned instead of passing through a random
N x N scramble.

Noise scale: the spec says N(0, 0.02**2) on every entry. For a full circulant
at c=8, g=8, groups=1 the fan-in is 512 taps, so unscaled 0.02 noise perturbs
the output by ~0.02*sqrt(512) = 0.45 relative -- nowhere near identity. The
noise is therefore scaled as 0.02 / sqrt(fan_in), fan_in = (c_in/groups)*k*k,
which gives ~0.02 relative perturbation regardless of shape and is what makes
the identity check in preflight hold at 0.05 for every configured op.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("dense", "circulant", "lowrank", "dilated")

# "dilated" is "circulant" with zero padding instead of circular padding, and it
# exists as the CONTROL for the whole mechanism. Unfolded, a per-feature
# circulant over a g-by-g lattice of P-pixel patches IS a depthwise g-by-g
# convolution with dilation P -- the fold is a way of writing it. The only thing
# the fold adds over a standard dilated depthwise conv is that the lattice wraps
# at the image border where a normal conv zero-pads. Same parameters, same
# compute, same everything else. If "dilated" matches "circulant" then the fold
# contributed nothing beyond notation and the result is about placement; if
# "circulant" wins, the wraparound is the finding.
INIT_NOISE = 0.02


class LatticeMix(nn.Module):
    def __init__(self, grid: int, c_in: int, c_out: int, mode: str = "dense",
                 groups: int = 1, rank: int = 1, kernel: int | None = None) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} must be one of {MODES}")
        if grid < 1:
            raise ValueError(f"grid {grid} must be >= 1")
        if groups < 1 or c_in % groups or c_out % groups:
            raise ValueError(f"groups {groups} must be >= 1 and divide c_in {c_in} "
                             f"and c_out {c_out}")
        if rank < 1:
            raise ValueError(f"rank {rank} must be >= 1")
        if mode != "lowrank" and rank != 1:
            raise ValueError(f"rank {rank} only applies to mode 'lowrank'")
        if mode == "dilated" and groups != c_in and c_in == c_out:
            pass  # grouping is the caller's choice here exactly as for circulant
        if mode == "dense" and kernel is not None:
            raise ValueError("kernel only applies to circulant/lowrank modes")
        if kernel is None:
            kernel = grid
        if kernel < 1 or kernel > grid:
            raise ValueError(f"kernel {kernel} must be in [1, grid={grid}]: a circular "
                             "pad wider than the lattice is not defined")

        self.grid, self.n = grid, grid * grid
        self.c_in, self.c_out = c_in, c_out
        self.mode, self.groups, self.rank, self.kernel = mode, groups, rank, kernel
        n = self.n

        if mode == "dense":
            # The 1x1 over folded channels: exactly the old nn.Conv2d(c_in*N,
            # c_out*N, 1, groups=groups, bias=False), same shape, same key.
            self.weight = nn.Parameter(torch.empty(c_out * n, c_in * n // groups, 1, 1))
            self.alpha = None
            nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        else:
            k = kernel
            self.weight = nn.Parameter(torch.empty(c_out * rank, c_in // groups, k, k))
            if mode == "lowrank":
                self.alpha = nn.Parameter(torch.empty(c_out, grid, grid, rank))
            else:
                self.alpha = None
            self._init_mix()

    # ------------------------------------------------------------------ init

    def _init_mix(self) -> None:
        k, r = self.kernel, self.rank
        cpg = self.c_in // self.groups                       # in features per group
        fan_in = cpg * k * k
        noise = INIT_NOISE / math.sqrt(fan_in)
        with torch.no_grad():
            if self.c_in == self.c_out:
                w = self.weight.view(self.c_out, r, cpg, k, k)
                w.zero_()
                for o in range(self.c_out):
                    # Output feature o reads input feature o, which sits at
                    # local index o % cpg inside its group. Basis 0 only.
                    w[o, 0, o % cpg, k // 2, k // 2] = 1.0
                self.weight.add_(torch.randn_like(self.weight) * noise)
                if self.alpha is not None:
                    self.alpha.zero_()
                    self.alpha[..., 0] = 1.0
                    self.alpha.add_(torch.randn_like(self.alpha) * INIT_NOISE)
            else:
                nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
                if self.alpha is not None:
                    # No identity to start from: let every basis participate
                    # equally so none is dead at step 0.
                    self.alpha.fill_(1.0 / r)
                    self.alpha.add_(torch.randn_like(self.alpha) * INIT_NOISE)

    # --------------------------------------------------------------- forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "dense":
            return F.conv2d(x, self.weight, None, groups=self.groups)

        b, cn, ph, pw = x.shape
        if cn != self.c_in * self.n:
            raise ValueError(f"expected {self.c_in * self.n} folded channels, got {cn}")
        g, k = self.grid, self.kernel
        # channel-major: [B, c_in, g, g, P, P] -> [B, P, P, c_in, g, g]
        out = x.view(b, self.c_in, g, g, ph, pw).permute(0, 4, 5, 1, 2, 3)
        out = out.reshape(b * ph * pw, self.c_in, g, g)
        lead, trail = k // 2, k - 1 - k // 2
        if k > 1:
            # The control differs from circulant here and nowhere else.
            pad_mode = "circular" if self.mode != "dilated" else "constant"
            out = F.pad(out, (lead, trail, lead, trail), mode=pad_mode)
        out = F.conv2d(out, self.weight, None, groups=self.groups)   # [B*P*P, c_out(*rank), g, g]
        if self.mode == "lowrank":
            out = out.view(b * ph * pw, self.c_out, self.rank, g, g)
            out = torch.einsum("borij,oijr->boij", out, self.alpha)
        out = out.view(b, ph, pw, self.c_out, g, g).permute(0, 3, 4, 5, 1, 2)
        return out.reshape(b, self.c_out * self.n, ph, pw)

    # ------------------------------------------------------------------ cost

    @property
    def mix_kernel(self) -> nn.Parameter:
        """The mixing weight, whatever the mode (alias of `weight`)."""
        return self.weight

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def dense_equivalent_params(self) -> int:
        """What a dense (position-specific) mix of the same c_in/c_out/groups costs."""
        return self.c_out * self.c_in * self.n * self.n // self.groups

    @property
    def macs_per_output_element(self) -> int:
        """Multiply-adds per output scalar, for the preflight MAC count."""
        if self.mode == "dense":
            return self.c_in * self.n // self.groups
        per_basis = (self.c_in // self.groups) * self.kernel * self.kernel
        if self.mode in ("circulant", "dilated"):
            return per_basis
        return per_basis * self.rank + self.rank

    def extra_repr(self) -> str:
        s = (f"grid={self.grid}, c {self.c_in}->{self.c_out}, mode={self.mode}, "
             f"groups={self.groups}")
        if self.mode != "dense":
            s += f", kernel={self.kernel}"
        if self.mode == "lowrank":
            s += f", rank={self.rank}"
        return s + f", params={self.n_params} (dense {self.dense_equivalent_params})"
