"""Constellation re-encoding of the input (--wavelet const | stars), a deterministic transform
applied to every batch on the device, after the augmentation and before the model, identically
for train, val and test -- the same slot and contract as data_aug/wavelet.py.

=== WHAT IT COMPUTES ===

Each channel of the image is read as a graph on the pixel grid: blocks are stars, neighbouring
blocks are linked. At scale s (s = 1, 2, 4, ... for levels 0 .. J-1):

    star    c_s[m, n] = mean of x over the s x s block starting at (m, n)
    links   E^h_s[m, n] = c_s[m, n + s]     - c_s[m, n]     the star to the right
            E^v_s[m, n] = c_s[m + s, n]     - c_s[m, n]     the star below
            E^d_s[m, n] = c_s[m + s, n + s] - c_s[m, n]     the diagonal star

A star at scale s and its neighbour at distance s are adjacent blocks, so the links join stars
that touch. In graph terms the star band is a signal on the nodes and the link bands are its
image under the incidence matrix (a discrete gradient): around every closed loop the links sum
to zero, E^h[m, n] + E^v[m, n+s] - E^h[m+s, n] - E^v[m, n] = 0.

Haar (data_aug/wavelet.py) is the same idea with links only INSIDE a 2 x 2 block, which merge
into the next level's star -- a tree. Here neighbouring stars of the same scale are linked
directly -- a grid graph per scale.

All bands are kept at full resolution (undecimated, like the starlet / a-trous transform), so
they stack as channels, and the representation is lossless: the scale-1 star band is the image.
It is redundant (4J numbers per pixel), which a CNN input can afford.

Borders: stars are replicate-padded, so a block or a link that would leave the image sees the
edge value; links that cross the border are 0 (no star beyond the edge).

Kinds:
    const   star + 3 links per scale: 4J bands per channel, order (star, h, v, d) per scale
    stars   control: the J star bands alone, same scales -- const minus the links
    hconst  the hyperbolic constellation (below): 4J bands per channel, (star, h, v, up) per scale
and two ablations of hconst, so star type and link type can be varied one at a time:
    hstars  the hyperbolic (Poisson) star bands alone -- hconst minus the links; vs stars: star type
    pconst  Poisson stars + const's h, v, d links; vs const: star type, vs hconst: up vs d link
    uconst  box stars + hconst's h, v, up links (up = the 2s box star minus the s one): completes
            the 2 x 3 factorial {box, Poisson} stars x {none, h v d, h v up} links

=== THE HYPERBOLIC CONSTELLATION (hconst) ===

The (position, scale) space of a multiscale transform is the upper half-space model of
hyperbolic 3-space H^3 = {(x, a): x in R^2, a > 0}, ds^2 = (|dx|^2 + da^2) / a^2, and the image
lives on its boundary at infinity, a = 0. hconst places the stars in H^3 by the hyperbolic
Poisson transform -- the extension of the image into H^3 that is harmonic for the HYPERBOLIC
Laplacian (Helgason):

    u(x, a) = sum_y P_a(x - y) f(y),      P_a(r) proportional to (a / (a^2 + |r|^2))^2

(exponent n - 1 = 2 for H^3; the Euclidean half-space Poisson kernel would be a / (a^2+r^2)^1.5).
The kernel is centred and heavy-tailed (~ r^-4), so every star carries long-range context, unlike
the box stars of const. Star heights a = s / 2 for s = 2, 4, ...; at s = 1 the star is the
boundary value itself, the image (a -> 0), so hconst is lossless like const.

Links per scale: h and v join the neighbouring star at distance s (as const); `up` joins the
star to its parent at the same x and twice the height, u(x, 2a) - u(x, a) -- a step of
hyperbolic length log 2 along a vertical geodesic. On this dyadic lattice every link of one type
has the same hyperbolic length (h, v: arccosh 3; up: log 2), because the lattice is a regular
tiling of H^3; dividing by it would be a constant that the model's input BatchNorm absorbs, so
the bands hold the plain differences. Borders: reflect padding for the Poisson extension,
replicate for the links (as const). The kernel is truncated at radius 8a (it keeps all but about
(1/8)^2 of its mass) and renormalised; the convolution runs through the FFT.

=== INPUT AND OUTPUT ===

As data_aug/wavelet.py: undo the data config's normalisation (back to [0, 1]), optionally
collapse RGB to gray (`gray`, right for BreastMNIST), transform each channel. Stars are in
[0, 1], links signed in [-1, 1]. Output (B, C * bands, H, W), channel-major. No standardisation
here: the sr_<bb>_in<C> models open with a BatchNorm over the input channels.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

KINDS = ("const", "stars", "hconst", "hstars", "pconst", "uconst")
LINKS = ("h", "v", "d")
HLINKS = ("h", "v", "up")


def stars_at(x: torch.Tensor, s: int) -> torch.Tensor:
    """Mean of each s x s block starting at every pixel, replicate-padded: (B, C, H, W) -> same."""
    if s == 1:
        return x
    return F.avg_pool2d(F.pad(x, (0, s - 1, 0, s - 1), mode="replicate"), s, stride=1)


def links_at(c: torch.Tensor, s: int) -> torch.Tensor:
    """Differences from each star to its neighbour s away: (B, C, H, W) -> (B, C, 3, H, W), h v d."""
    H, W = c.shape[-2:]
    p = F.pad(c, (0, s, 0, s), mode="replicate")
    return torch.stack([p[..., :H, s:s + W] - c, p[..., s:s + H, :W] - c, p[..., s:s + H, s:s + W] - c], 2)


def poisson_kernel(a: float, R: int, dtype=torch.float32, device=None) -> torch.Tensor:
    """The hyperbolic Poisson kernel of H^3 at height a on a (2R+1)^2 grid, summing to 1."""
    r = torch.arange(-R, R + 1, dtype=dtype, device=device)
    k = (a / (a * a + r.view(-1, 1) ** 2 + r.view(1, -1) ** 2)) ** 2
    return k / k.sum()


def hyperbolic_stars(x: torch.Tensor, s: int) -> torch.Tensor:
    """The hyperbolic Poisson extension of x at height a = s / 2 (x itself at s = 1)."""
    if s == 1:
        return x
    H, W = x.shape[-2:]
    a = s / 2
    R = int(min(8 * a, H - 1, W - 1))
    xp = F.pad(x, (R, R, R, R), mode="reflect")
    Hp, Wp = xp.shape[-2:]
    k = torch.zeros(Hp, Wp, dtype=x.dtype, device=x.device)
    k[:2 * R + 1, :2 * R + 1] = poisson_kernel(a, R, x.dtype, x.device)
    k = torch.roll(k, (-R, -R), (0, 1))                       # centre at the origin
    y = torch.fft.irfft2(torch.fft.rfft2(xp) * torch.fft.rfft2(k), s=(Hp, Wp))
    return y[..., R:R + H, R:R + W]                           # no wrap-around reaches the crop


class ConstellationTransform:
    def __init__(self, kind: str = "const", levels: int = 3, mean=(0.0,) * 3, std=(1.0,) * 3,
                 gray: bool = True):
        if kind not in KINDS:
            raise ValueError(f"--wavelet {kind!r}: expected one of {KINDS}")
        if int(levels) < 1:
            raise ValueError(f"--wavelet-levels must be >= 1, got {levels}")
        self.kind, self.levels, self.gray = kind, int(levels), bool(gray)
        self.scales = [2 ** j for j in range(self.levels)]
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)

    @property
    def per_channel(self) -> int:
        return self.levels * (1 if self.kind in ("stars", "hstars") else 4)

    def out_channels(self, in_channels: int = 3) -> int:
        return (1 if self.gray else in_channels) * self.per_channel

    def band_names(self, in_channels: int = 3):
        links = {"const": LINKS, "stars": (), "hconst": HLINKS, "hstars": (), "pconst": LINKS, "uconst": HLINKS}[self.kind]
        names = [f"s{s}:{b}" for s in self.scales for b in ("star",) + links]
        chans = [""] if self.gray else [f"c{i}:" for i in range(in_channels)]
        return [c + n for c in chans for n in names]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """The bands of a [0, 1] image: (B, C, H, W) -> (B, C * per_channel, H, W)."""
        B, C, H, W = x.shape
        bands = []
        if self.kind == "hconst":
            up = hyperbolic_stars(x, self.scales[0])
            for s in self.scales:
                c, up = up, hyperbolic_stars(x, 2 * s)
                bands += [c.unsqueeze(2), links_at(c, s)[:, :, :2], (up - c).unsqueeze(2)]
            return torch.cat(bands, 2).reshape(B, C * self.per_channel, H, W)
        if self.kind == "uconst":
            for s in self.scales:
                c = stars_at(x, s)
                bands += [c.unsqueeze(2), links_at(c, s)[:, :, :2], (stars_at(x, 2 * s) - c).unsqueeze(2)]
            return torch.cat(bands, 2).reshape(B, C * self.per_channel, H, W)
        star = hyperbolic_stars if self.kind in ("hstars", "pconst") else stars_at
        for s in self.scales:
            c = star(x, s)
            bands.append(c.unsqueeze(2))
            if self.kind in ("const", "pconst"):
                bands.append(links_at(c, s))
        return torch.cat(bands, 2).reshape(B, C * self.per_channel, H, W)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.mean.device != x.device:
            self.mean, self.std = self.mean.to(x.device), self.std.to(x.device)
        x = x.float() * self.std + self.mean                  # back to [0, 1]
        if self.gray:
            x = x.mean(1, keepdim=True)
        return self.encode(x).contiguous()

    def __repr__(self):
        return f"ConstellationTransform(kind={self.kind!r}, scales={self.scales}, gray={self.gray})"
