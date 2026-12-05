#!/usr/bin/env python3
"""Check the fold is exact, build every config, and print the cost table.

    python src/models/patchnet/preflight.py [num_classes]

Exits non-zero if any config exceeds the budget, so the launcher refuses to
start a run that cannot fit. Budget: 1,000,000 total parameters per config,
800,000 in any single layer. The single-layer cap is the one that bites: a
folded pointwise costs N**2 * a * b, so it is the fine-grid early stages that
get expensive, never the deep ones.

The fold checks come first and are hard asserts, because every claim the family
makes is false if folding is not an exact, channel-major reshape. The init
checks are the second gate: every residual stage must start as an exact
identity (a zeroed branch-final norm) and every config must produce finite,
non-degenerate logits before a single step is taken.

The regularisation gate is third: every config is also built at
drop_path_rate=0.1 / drop_rate=0.3 and checked to be bit-identical across two
eval forwards (DropPath must be an exact no-op at eval) and NOT identical
across two train forwards (it must actually fire), with parameter counts pinned
to the values the measured runs used -- DropPath adds no parameters, so any
drift means the architecture moved.

The lattice-mix gate is fourth (latticemix.py): a standalone circulant
LatticeMix must commute with lattice shifts (roll the g x g lattice before ==
roll after) at groups=1 and groups=c, and circulant/lowrank instances with
c_in == c_out must map a random input to itself within 5% at init (the gMLP
near-identity init). The four original configs' parameter counts are pinned,
so the dense path is provably unchanged in cost, and every lattice op's actual
parameter count is printed next to what the dense equivalent would cost.
"""

from __future__ import annotations

import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import torch
import torch.nn as nn

from models.patchnet.blurpool import MaxBlurPool
from models.patchnet.fold import fold, unfold
from models.patchnet.latticemix import LatticeMix
from models.patchnet.net import ALL_NAMES, IMG, build
from models.patchnet.stage import LatticeStage, PatchAffine

MAX_TOTAL_PARAMS = 1_000_000
MAX_LAYER_PARAMS = 800_000
LOGIT_STD_RANGE = (1e-4, 1e2)

# Parameter counts at 2 classes. Published configs are pinned to their measured
# counts; follow-up arms are pinned to their architecture counts. The dense
# LatticeMix path must cost exactly what the nn.Conv2d 1x1 it replaced cost.
EXPECTED_PARAMS_2CLS = {
    "conv_base": 85_338,
    "conv_base_wide": 96_851,  # widths 25/52/68/85: conv_lattice's count (96_858) with no lattice stage
    "purefold": 191_282,
    "cashout4": 510_610,
    "cashout2": 418_450,
    "latelocal": 48_922,
    "latefold_ds": 55_450,
    "latefold_cs": 55_450,
    "latefold_c": 135_322,
    "latefold_d": 135_322,
    "latefold_dp": 80_026,     # 55_450 - 2*(128+128) shared affines + 2*(2*3136+2*3136) per-patch
    "conv_lattice": 96_858,    # conv_base 85_338 + one shared lattice stage at 80 (11_520)
    "conv_lattice_k3_d4": 93_658,  # same stage, 3x3 lattice kernel at dilation 4
    "conv_lattice_k5_d4": 94_938,  # same stage, 5x5 lattice kernel at dilation 4
    "conv_lattice_k7_d2": 96_858,  # same parameter count; grid 14 gives dilation 2
    "conv_lattice_k7_d1": 96_858,  # same parameter count; grid 28 gives dilation 1
    "conv_lattice_56": 90_714,     # 7x7 dilation-4 stage at 48 channels on the 56x56 map
    "conv_lattice_pre": 93_530,# conv_base + one shared lattice stage at 64 (8_192)
    "conv_lattice2": 108_378,  # conv_base + two lattice stages at 80
    "latelocal_bn": 48_922,    # == latelocal: BN and GN(1) both carry one affine per channel
    "conv_base_ln": 85_338,    # == conv_base: GN(1)+GELU for BN+ReLU, same affines
    "conv_lattice_ln": 96_858, # == conv_lattice, same reason
}
CHECK_DROP_PATH_RATE = 0.1
CHECK_DROP_RATE = 0.3
IDENTITY_INIT_REL_TOL = 0.05


# ------------------------------------------------------------------ checks ---

def check_fold() -> None:
    x = torch.randn(2, 5, 56, 56)
    for g in (1, 2, 4, 7, 8):
        f = fold(x, g)
        assert f.shape == (2, 5 * g * g, 56 // g, 56 // g), f"fold shape wrong at g={g}"
        assert torch.equal(unfold(f, g, 5), x), f"fold/unfold not inverse at g={g}"
    assert fold(x, 1) is x, "fold at g==1 must return the input object unchanged"
    assert unfold(x, 1, 5) is x, "unfold at g==1 must return the input object unchanged"

    # Channel-major: folded channel k*N + p is patch p of feature k.
    for g in (2, 4, 7, 8):
        n, ph = g * g, 56 // g
        f = fold(x, g)
        for k in (0, 3):
            for p in (0, 1, n - 1):
                gi, gj = divmod(p, g)
                want = x[:, k, gi * ph:(gi + 1) * ph, gj * ph:(gj + 1) * ph]
                assert torch.equal(f[:, k * n + p], want), \
                    f"fold is not channel-major at g={g}, k={k}, p={p}"

    for bad_g in (3, 5):
        try:
            fold(torch.randn(1, 2, 56, 56), bad_g)
        except ValueError:
            pass
        else:
            raise AssertionError(f"fold should reject g={bad_g} against 56x56")
    print(f"fold ok: exact roundtrip and channel-major for g in (1, 2, 4, 7, 8)")


def check_init(name, model, out) -> None:
    """Residual branches start at exact identity; logits start sane."""
    zeroed = [n for n, p in model.named_parameters()
              if n.endswith("weight") and p.dim() == 1 and torch.all(p == 0)]
    if model.n_residual:
        assert zeroed, (f"{name}: {model.n_residual} residual op(s) but no norm weight is "
                        "exactly zero at init -- ReZero init did not take")
        assert len(zeroed) == model.n_residual, (
            f"{name}: {len(zeroed)} zeroed norm weights for {model.n_residual} residual "
            f"ops -- {zeroed}")
    else:
        assert not zeroed, f"{name}: has no residual op but zeroed norms {zeroed}"

    assert torch.isfinite(out).all(), f"{name}: non-finite logits at init"
    std = out.std().item()
    lo, hi = LOGIT_STD_RANGE
    assert lo < std < hi, (f"{name}: logit std {std:.3e} at init outside "
                           f"[{lo:g}, {hi:g}] -- init is broken")


def check_drop_path(name, x, num_classes) -> tuple[tuple[tuple[int, float], ...], int]:
    """Build at drop_path_rate=0.1 / drop_rate=0.3 and check both modes.

    Returns the assigned per-residual-block rates and the parameter count, so the
    caller can confirm neither changed against the plain build.
    """
    torch.manual_seed(0)
    m = build(name, num_classes, drop_path_rate=CHECK_DROP_PATH_RATE, dropout=CHECK_DROP_RATE)

    rates = m.drop_path_rates
    assert len(rates) == m.n_residual, f"{name}: {len(rates)} rates for {m.n_residual} residuals"
    for i, b in enumerate(m.blocks):
        has = getattr(b, "drop_path", None) is not None
        assert has == bool(getattr(b, "residual", False)), (
            f"{name}: op{i} residual={getattr(b, 'residual', False)} but "
            f"drop_path {'present' if has else 'absent'} -- DropPath belongs on "
            "residual branches and nowhere else")
    if m.n_residual:
        # Ramp is rate*(i+1)/k: every residual block gets a live rate, the last
        # gets the full one. An earlier rule started the ramp at 0, which made
        # stochastic depth a silent no-op on any model with a single residual
        # block -- cashout2 has exactly one. Assert against that regression.
        assert rates[0][1] > 0.0, \
            f"{name}: first residual block has rate 0 -- the ramp is dead on single-residual models"
        assert abs(rates[-1][1] - CHECK_DROP_PATH_RATE) < 1e-12, \
            f"{name}: last residual block should get the full rate, got {rates[-1][1]}"
        assert all(a[1] <= b[1] for a, b in zip(rates, rates[1:])), \
            f"{name}: rates are not monotonically increasing with depth: {rates}"

    # Head dropout actually arrived.
    assert abs(m.head.drop.p - CHECK_DROP_RATE) < 1e-12, \
        f"{name}: drop_rate {CHECK_DROP_RATE} did not reach the head (p={m.head.drop.p})"

    # Eval: an exact no-op, twice bit-identical.
    m.eval()
    with torch.no_grad():
        a, b = m(x), m(x)
    assert torch.equal(a, b), f"{name}: eval forward is not deterministic -- DropPath is not identity"

    # Train: the same input must NOT give the same answer, for any config with a
    # non-zero rate anywhere. Kept as a whole-model check rather than a per-block
    # one so it stays valid whatever the ramp does.
    # BatchNorm in train mode updates running stats but does not perturb the
    # forward itself, so a difference here can only come from DropPath.
    # At init every residual branch is an exact zero (the ReZero norm zeroing),
    # so dropping a branch would provably change nothing and the test below
    # would pass on a DropPath that does not exist. Un-zero the branch norms
    # first: this instance is a probe, never trained.
    for i, _ in rates:
        nn.init.ones_(getattr(m.blocks[i], "branch_scale", m.blocks[i].branch_norm).weight)

    m.train()
    m.head.drop.p = 0.0     # otherwise head dropout, not DropPath, is what differs
    live = max((r for _, r in rates), default=0.0) > 0.0
    torch.manual_seed(1)
    differs = False
    for _ in range(8):        # a lucky all-survive draw is possible, not 8 of them
        with torch.no_grad():
            if not torch.equal(m(x), m(x)):
                differs = True
                break
    if live:
        assert differs, (f"{name}: train forwards are identical over 8 tries with rates "
                         f"{rates} -- DropPath is not firing")
    else:
        # No live rate anywhere (conv_base has no residual; cashout2 has exactly
        # one, which the linear rule puts at 0). Nothing else in the model may be
        # stochastic, so this doubles as the control for the assert above.
        assert not differs, (f"{name}: train forwards differ with every rate at 0 "
                             f"({rates}) -- something other than DropPath is stochastic")
    m.head.drop.p = CHECK_DROP_RATE
    return rates, n_params(m)


# ------------------------------------------------------------- lattice mix ---

def _roll_lattice(x: torch.Tensor, c: int, g: int, dr: int, dc: int) -> torch.Tensor:
    """Shift the g x g patch lattice of a channel-major folded tensor by (dr, dc)."""
    b, _, ph, pw = x.shape
    return torch.roll(x.view(b, c, g, g, ph, pw), (dr, dc), (2, 3)).reshape(b, c * g * g, ph, pw)


def check_circulant_equivariance(g: int = 8, c: int = 8) -> None:
    """circulant(shift(x)) == shift(circulant(x)) on the lattice, for every shift tried.

    This is the property the whole change exists for: a dense mix has no reason
    to satisfy it, a circulant one satisfies it by construction. Kernel is
    randomised (unit-scale) so the test is not passing on a near-identity."""
    torch.manual_seed(0)
    x = torch.randn(2, c * g * g, 3, 3)
    for groups in (1, c):
        for kernel in (g, 3):
            m = LatticeMix(g, c, c, "circulant", groups=groups, kernel=kernel)
            with torch.no_grad():
                nn.init.normal_(m.mix_kernel, std=1.0 / ((c // groups) * kernel * kernel) ** 0.5)
                y = m(x)
                for dr, dc in ((1, 0), (0, 1), (3, 5), (g - 1, 2)):
                    a = m(_roll_lattice(x, c, g, dr, dc))
                    b = _roll_lattice(y, c, g, dr, dc)
                    assert torch.allclose(a, b, rtol=1e-4, atol=1e-4), (
                        f"circulant LatticeMix is not shift-equivariant at g={g}, c={c}, "
                        f"groups={groups}, kernel={kernel}, shift=({dr},{dc}): "
                        f"max err {(a - b).abs().max().item():.3e}")
            # And the dense mode must NOT be, or the test is vacuous.
            if kernel == g:
                d = LatticeMix(g, c, c, "dense", groups=groups)
                with torch.no_grad():
                    yd = d(x)
                    assert not torch.allclose(d(_roll_lattice(x, c, g, 1, 0)),
                                              _roll_lattice(yd, c, g, 1, 0), rtol=1e-3, atol=1e-3), \
                        "dense LatticeMix came out shift-equivariant -- the check is vacuous"
            print(f"equivariance ok: circulant LatticeMix g={g} c={c} groups={groups} "
                  f"kernel={kernel}  (params {m.n_params:,} vs dense {m.dense_equivalent_params:,}); "
                  f"dense mode is not equivariant")


def check_stage_equivariance(grid: int = 7, c: int = 64, P: int = 4) -> None:
    """The whole STAGE, not just the mix, must be shift-equivariant when
    shared_spatial=True -- and must NOT be when False, or the test is vacuous.

    Roll the input by one whole patch and compare the rolled output to the
    output of the rolled input. The probe's 3x3 depthwise is switched to
    circular padding for the test: the model itself zero-pads, which leaves a
    one-pixel border artefact, and because the lattice mix is global that
    artefact reaches every position, so no interior margin isolates it. With
    every operator wrapping, cyclic-shift equivariance is exact and can be
    asserted at 1e-4; the model is then equivariant up to boundary effects,
    the same caveat any convolutional network carries. Also assert
    structurally that no parameter in the shared stage is indexed by patch.
    """
    R = grid * P
    # (shared_spatial, patch_affine) -> must be equivariant?  The per-patch
    # affine arm is asserted NON-equivariant: it exists to break the symmetry.
    for shared, paff, want in ((True, False, True), (False, False, False), (True, True, False)):
        torch.manual_seed(0)
        st = LatticeStage(grid, c, c, lattice_groups=c, mix="circulant",
                          shared_spatial=shared, patch_affine=paff).eval()
        st.dw.padding_mode = "circular"              # test-only: make every operator wrap
        nn.init.ones_(st.branch_scale.weight)         # branch is zero at init; make it live
        if paff:                                      # identity affine IS equivariant; perturb it
            with torch.no_grad():
                for m in st.modules():
                    if isinstance(m, PatchAffine):
                        m.weight.add_(0.5 * torch.randn_like(m.weight))
        x = torch.randn(1, c, R, R)
        with torch.no_grad():
            y = st(x)
            ys = st(torch.roll(x, (P, P), (2, 3)))
        diff = (torch.roll(y, (P, P), (2, 3)) - ys).abs().max().item()
        eq = diff < 1e-4
        assert eq == want, (f"LatticeStage shared_spatial={shared} patch_affine={paff}: "
                            f"equivariant={eq} (max interior diff {diff:.2e}), expected {want}")
        folded = grid * grid * c
        per_patch = [n for n, p in st.named_parameters() if folded in p.shape]
        per_patch += [n + ".*" for n, m in st.named_modules() if isinstance(m, PatchAffine)]
        assert bool(per_patch) == (not want), (
            f"shared_spatial={shared} patch_affine={paff}: per-patch parameters {per_patch}")
        n_p = sum(p.numel() for p in st.parameters())
        print(f"stage equivariance {'ok' if eq else 'absent'}: shared_spatial={shared} "
              f"patch_affine={paff} grid={grid} c={c}  params {n_p:,}  cyclic shift diff {diff:.1e}"
              f"{'' if want else '  (per-patch: ' + ', '.join(per_patch) + ')'}")


def check_identity_init(g: int = 8, c: int = 8) -> None:
    """At init, circulant and lowrank with c_in == c_out are the identity mix to 5%."""
    torch.manual_seed(0)
    x = torch.randn(2, c * g * g, 3, 3)
    for m in (LatticeMix(g, c, c, "circulant", groups=1),
              LatticeMix(g, c, c, "circulant", groups=c),
              LatticeMix(g, c, c, "lowrank", groups=1, rank=4),
              LatticeMix(g, c, c, "lowrank", groups=c, rank=4)):
        with torch.no_grad():
            rel = ((m(x) - x).norm() / x.norm()).item()
        assert rel < IDENTITY_INIT_REL_TOL, (
            f"{m.mode} LatticeMix groups={m.groups} rank={m.rank}: relative deviation from "
            f"identity {rel:.4f} at init, tolerance {IDENTITY_INIT_REL_TOL}")
        extra = f" rank={m.rank}" if m.mode == "lowrank" else ""
        print(f"identity init ok: {m.mode:<9} g={g} c={c} groups={m.groups}{extra}  "
              f"|f(x)-x|/|x| = {rel:.4f} < {IDENTITY_INIT_REL_TOL}")
    # A stem-shaped instance (c_in != c_out) must not be near-identity-shaped:
    # it uses kaiming and simply has to be finite.
    m = LatticeMix(g, 3, c, "circulant", groups=1)
    with torch.no_grad():
        assert torch.isfinite(m(torch.randn(2, 3 * g * g, 3, 3))).all()


def lattice_op_rows(name: str, model: nn.Module) -> list[tuple]:
    rows = []
    for i, b in enumerate(model.blocks):
        if isinstance(b, LatticeStage):
            pw = b.pw
            rows.append((name, i, b.grid, b.cpp_in, b.cpp_out, pw.mode, pw.groups,
                         pw.kernel if pw.mode != "dense" else "-",
                         pw.rank if pw.mode == "lowrank" else "-",
                         pw.n_params, pw.dense_equivalent_params))
    return rows


# ------------------------------------------------------------------- costs ---

def count_macs(model: nn.Module, x: torch.Tensor) -> int:
    total = [0]
    handles = []

    def conv_hook(m, _i, out):
        b = out.shape[0]
        k = m.kernel_size[0] * m.kernel_size[1]
        total[0] += out.numel() // b * (m.in_channels // m.groups) * k

    def linear_hook(m, _i, out):
        total[0] += (out.numel() // out.shape[0]) * m.in_features

    def blur_hook(m, _i, out):
        total[0] += (out.numel() // out.shape[0]) * 9

    def mix_hook(m, _i, out):
        # LatticeMix drives F.conv2d on raw parameters (no nn.Conv2d inside),
        # so it is counted here. Dense mode gives exactly what the old 1x1
        # conv_hook gave: out * c_in*N/groups.
        total[0] += (out.numel() // out.shape[0]) * m.macs_per_output_element

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, MaxBlurPool):
            handles.append(m.register_forward_hook(blur_hook))
        elif isinstance(m, LatticeMix):
            handles.append(m.register_forward_hook(mix_hook))
    with torch.no_grad():
        model.eval()(x)
    for h in handles:
        h.remove()
    return total[0]


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def largest_layer(model: nn.Module) -> tuple[str, int]:
    best = ("-", 0)
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, LatticeMix)):
            n = sum(p.numel() for p in module.parameters(recurse=False) if p.requires_grad)
            if n > best[1]:
                best = (name or "<root>", n)
    return best


# -------------------------------------------------------------------- main ---

def main(num_classes: int = 2) -> int:
    check_fold()
    check_circulant_equivariance()
    check_stage_equivariance()
    check_identity_init()
    torch.manual_seed(0)
    x = torch.randn(2, 3, IMG, IMG)

    rows = {}
    drop_rates: dict[str, tuple] = {}
    for name in ALL_NAMES:
        m = build(name, num_classes)
        with torch.no_grad():
            out = m.eval()(x)
            # The logit-scale check runs the forward in TRAIN mode. In eval
            # mode BatchNorm at init is the identity (running mean 0, var 1),
            # so a BN model's activations shrink through every GELU/ReLU layer
            # unopposed and GAP over ~1k positions divides the remainder by
            # another ~30; convmixer read 6e-5 on one machine and 1.2e-4 on
            # another from the same seed. Training never sees that state --
            # on the first step BN normalises each layer from batch stats --
            # so eval-mode logit std at init is not the quantity that decides
            # whether the model trains. GroupNorm models are identical in both
            # modes, so nothing changes for the fold arms. DropPath is 0 at the
            # default build and Dropout only rescales, so train mode adds no
            # other randomness here. Running stats get touched on a probe
            # model that is discarded.
            out_train = m.train()(x)
            m.eval()
        assert out.shape == (2, num_classes), f"{name}: bad output {tuple(out.shape)}"
        check_init(name, m, out_train)
        rows[name] = (m, n_params(m), count_macs(m, x), largest_layer(m))

        # Same architecture, regularisation on: shapes, params and both modes.
        rates, reg_params = check_drop_path(name, x, num_classes)
        assert reg_params == rows[name][1], (
            f"{name}: {reg_params:,} params with drop_path vs {rows[name][1]:,} without -- "
            "DropPath must add none")
        drop_rates[name] = rates

    base = rows["conv_base"][2]
    print()
    print(f"num_classes={num_classes}   budget: total <= {MAX_TOTAL_PARAMS:,}, "
          f"single layer <= {MAX_LAYER_PARAMS:,}")
    print()
    print(f"{'config':<14}{'params':>10}{'MACs':>14}{'vs base':>9}"
          f"{'head in':>9}{'resid':>7}  {'largest single layer':<32}")
    print("-" * 95)
    for name in ALL_NAMES:
        m, p, macs, (lname, lp) = rows[name]
        print(f"{name:<14}{p:>10,}{macs:>14,}{macs / base:>8.2f}x{m.head_features:>9}"
              f"{m.n_residual:>7}  {lname + ' ' + format(lp, ','):<32}")
    print()

    # Per lattice op: what the mix actually costs vs what a dense
    # (position-specific) mix of the same shape would cost. The N**2 -> N
    # collapse has to be visible here, op by op.
    print("lattice ops: actual mix params vs dense equivalent (c_out*c_in*N**2/groups)")
    print(f"{'config':<14}{'op':>4}{'grid':>6}{'cpp':>9}{'mode':>11}{'groups':>8}"
          f"{'kernel':>8}{'rank':>6}{'mix params':>12}{'dense equiv':>13}{'ratio':>8}")
    print("-" * 99)
    for name in ALL_NAMES:
        for (_, i, g, ci, co, mode, groups, kernel, rank, actual, dense) in lattice_op_rows(name, rows[name][0]):
            print(f"{name:<14}{i:>4}{g:>6}{f'{ci}->{co}':>9}{mode:>11}{groups:>8}"
                  f"{str(kernel):>8}{str(rank):>6}{actual:>12,}{dense:>13,}{dense / actual:>7.1f}x")
    print()
    for name in ALL_NAMES:
        m = rows[name][0]
        widths = ", ".join(f"op{i} g{g}: {w}" for i, g, w in m.effective_widths) or "none"
        print(f"{name}")
        print(f"    ladder            {m.ladder}")
        print(f"    effective width   {widths}")
        print(f"    head              {m.head_spec[0]}, {m.head_features} features")
        print(f"    residual ops      "
              f"{', '.join(f'op{i}' for i in m.residual_ops) or 'none'}")
        rates = drop_rates[name]
        print(f"    drop path @{CHECK_DROP_PATH_RATE:g}   "
              f"{', '.join(f'op{i}: {r:.4f}' for i, r in rates) or 'none (no residual block)'}")
    print()
    print(f"drop path ok: identity in eval, active in train, zero parameters "
          f"(built at drop_path_rate={CHECK_DROP_PATH_RATE:g}, drop_rate={CHECK_DROP_RATE:g})")
    print()

    ok = True
    for name in ALL_NAMES:
        _, p, _, (lname, lp) = rows[name]
        if num_classes == 2 and name in EXPECTED_PARAMS_2CLS and p != EXPECTED_PARAMS_2CLS[name]:
            print(f"FAIL {name}: {p:,} params, expected {EXPECTED_PARAMS_2CLS[name]:,} -- "
                  "the pinned architecture count changed")
            ok = False
        if p > MAX_TOTAL_PARAMS:
            print(f"FAIL {name}: {p:,} params > {MAX_TOTAL_PARAMS:,} total cap")
            ok = False
        if lp > MAX_LAYER_PARAMS:
            print(f"FAIL {name}: layer {lname} has {lp:,} params > "
                  f"{MAX_LAYER_PARAMS:,} single-layer cap")
            ok = False
    print("ok  " if ok else "FAIL", "all configs within budget" if ok else "over budget")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 2))
