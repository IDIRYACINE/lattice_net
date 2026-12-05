"""Wavelet re-encoding of the input (--wavelet), a deterministic transform applied to every batch
on the device, after the augmentation and before the model, identically for train, val and test.

=== WHAT IT COMPUTES ===

One level of the 2-D discrete wavelet transform (DWT) of an image x (H x W) with an orthonormal
two-channel filter bank -- low-pass h, high-pass g[n] = (-1)^n h[L-1-n] -- is four filterings
followed by keeping every second row and column:

    LL[i, j] = sum_{m, n} h[m] h[n] x[2i + m, 2j + n]      approximation (local average)
    LH[i, j] = sum_{m, n} h[m] g[n] x[2i + m, 2j + n]      detail: changes along x (vertical edges)
    HL[i, j] = sum_{m, n} g[m] h[n] x[2i + m, 2j + n]      detail: changes along y (horizontal edges)
    HH[i, j] = sum_{m, n} g[m] g[n] x[2i + m, 2j + n]      detail: diagonal

(m runs over rows, n over columns, indices wrap around: periodic extension). Each band is
H/2 x W/2, so the image becomes 4 channels with exactly as many numbers as before; with
orthonormal filters the map is a rotation (energy is preserved and x is recovered exactly by the
transpose). `levels` = J > 1 splits every band again (the full wavelet-packet tree), giving 4^J
channels at H/2^J -- every band has the same size, so they stack as channels. The usual Mallat
pyramid splits only LL again and its bands have different sizes; it cannot be stacked.

Filters:
    haar   h = [1, 1] / sqrt(2)                      each band reads one 2x2 block
    db2    h = [1+s3, 3+s3, 3-s3, 1-s3] / (4 sqrt 2)  Daubechies-4, overlapping 4x4 support
    db3    Daubechies-6
and a control that is NOT a wavelet:
    unshuffle   pixel unshuffle (space-to-depth): the same 4^J x H/2^J x W/2^J shape holding the
                raw pixels of each 2^J x 2^J block. Level-1 Haar is an orthogonal 4x4 mixing of
                exactly these four numbers, so a learnable first conv could in principle undo
                the difference; this arm separates "re-encoded into frequency bands" from
                "folded into channels at half resolution".

=== INPUT AND OUTPUT ===

The transform receives the batch the model would have received: normalised with the data
config's mean/std. It undoes that normalisation (back to [0, 1]), optionally collapses RGB to one
gray channel (`gray`, right for BreastMNIST, whose three channels are copies), applies the
transform per channel and divides by 2^J, so LL is the local mean, in [0, 1], and the detail
bands are signed and small. Output: (B, C * 4^J, H / 2^J, W / 2^J), channel-major (the bands of
channel 0, then of channel 1, ...), band order LL, LH, HL, HH per level. No standardisation of
the bands happens here: a model that takes it should open with a
BatchNorm over the input channels for that.

Deterministic and stateless: no randomness, no statistics, same output for the same image in
every split. Augmentation (flip, crop) happens BEFORE it, on the pixels, as it should -- flipping
the bands would not equal the bands of the flipped image.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_S3 = math.sqrt(3.0)
LOWPASS = {
    "haar": [1 / math.sqrt(2), 1 / math.sqrt(2)],
    "db2": [(1 + _S3) / (4 * math.sqrt(2)), (3 + _S3) / (4 * math.sqrt(2)),
            (3 - _S3) / (4 * math.sqrt(2)), (1 - _S3) / (4 * math.sqrt(2))],
    "db3": [0.3326705529509569, 0.8068915093133388, 0.4598775021193313,
            -0.13501102001039084, -0.08544127388224149, 0.035226291882100656],
}
KINDS = tuple(LOWPASS) + ("unshuffle",)
BANDS = ("LL", "LH", "HL", "HH")


def filter_bank(name: str, dtype=torch.float32) -> torch.Tensor:
    """The four 2-D analysis filters of `name`, (4, 1, L, L), in BANDS order."""
    h = torch.tensor(LOWPASS[name], dtype=torch.float64)
    L = h.numel()
    g = torch.tensor([(-1) ** n * LOWPASS[name][L - 1 - n] for n in range(L)], dtype=torch.float64)
    return torch.stack([torch.outer(a, b) for a, b in ((h, h), (h, g), (g, h), (g, g))]).unsqueeze(1).to(dtype)


class WaveletTransform:
    def __init__(self, kind: str = "haar", levels: int = 1, mean=(0.0,) * 3, std=(1.0,) * 3,
                 gray: bool = True):
        if kind not in KINDS:
            raise ValueError(f"--wavelet {kind!r}: expected one of {KINDS}")
        if int(levels) < 1:
            raise ValueError(f"--wavelet-levels must be >= 1, got {levels}")
        self.kind, self.levels, self.gray = kind, int(levels), bool(gray)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)
        self.bank = filter_bank(kind) if kind != "unshuffle" else None

    def out_channels(self, in_channels: int = 3) -> int:
        return (1 if self.gray else in_channels) * 4 ** self.levels

    def band_names(self, in_channels: int = 3):
        names = [""]
        for _ in range(self.levels):
            names = [p + b for p in names for b in BANDS]
        chans = [""] if self.gray else [f"c{i}:" for i in range(in_channels)]
        return [c + n for c in chans for n in names]

    def _level(self, x: torch.Tensor) -> torch.Tensor:
        """One analysis level on every channel: (B, C, H, W) -> (B, 4C, H/2, W/2)."""
        B, C, H, W = x.shape
        if H % 2 or W % 2:
            raise ValueError(f"wavelet level needs even height and width, got {H}x{W}")
        if self.bank is None:
            return F.pixel_unshuffle(x, 2)
        L = self.bank.shape[-1]
        if L > 2:   # periodic extension so the output is exactly H/2 x W/2 and the map orthogonal
            x = F.pad(x, (0, L - 2, 0, L - 2), mode="circular")
        w = self.bank.to(device=x.device, dtype=x.dtype).repeat(C, 1, 1, 1)
        return F.conv2d(x, w, stride=2, groups=C)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.mean.device != x.device:
            self.mean, self.std = self.mean.to(x.device), self.std.to(x.device)
        x = x.float() * self.std + self.mean                  # back to [0, 1]
        if self.gray:
            x = x.mean(1, keepdim=True)
        for _ in range(self.levels):
            x = self._level(x)
        if self.bank is not None:
            x = x / 2 ** self.levels                          # LL = local mean, in [0, 1]
        return x.contiguous()

    def __repr__(self):
        return f"WaveletTransform(kind={self.kind!r}, levels={self.levels}, gray={self.gray})"


def compose(*fns):
    """Chain batch functions, skipping None; None if nothing is left."""
    fns = [f for f in fns if f is not None]
    if not fns:
        return None
    if len(fns) == 1:
        return fns[0]

    def chained(x):
        for f in fns:
            x = f(x)
        return x
    return chained


class MappedLoader:
    """A loader whose input batches go through `fn` (the eval loaders under --wavelet).
    Everything else -- len, sampler, dataset, the prefetcher's attributes -- is the wrapped one's."""

    def __init__(self, loader, fn):
        self.loader, self.fn = loader, fn

    def __iter__(self):
        for x, y in self.loader:
            yield self.fn(x), y

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)


def build_wavelet(args, data_config):
    """The --wavelet transform, or None when it is off."""
    kind = getattr(args, "wavelet", None)
    if not kind or kind == "none":
        return None
    from data_aug.constellation import KINDS as CONST_KINDS, ConstellationTransform
    if kind == "logpolar":
        from data_aug.logpolar import LogPolarTransform
        return LogPolarTransform()
    if kind in CONST_KINDS:
        return ConstellationTransform(kind, getattr(args, "wavelet_levels", 1), data_config["mean"],
                                      data_config["std"], gray=not getattr(args, "wavelet_rgb", False))
    return WaveletTransform(kind, getattr(args, "wavelet_levels", 1), data_config["mean"], data_config["std"],
                            gray=not getattr(args, "wavelet_rgb", False))
