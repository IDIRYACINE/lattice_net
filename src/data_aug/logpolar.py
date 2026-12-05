"""Log-polar re-encoding of the input (--wavelet logpolar), a deterministic resampling applied to
every batch on the device, after the augmentation and before the model, identically for train,
val and test -- the same slot as data_aug/wavelet.py.

=== WHAT IT COMPUTES ===

The conformal map w = log z, z = (x - centre) as a complex number: pixel (r, theta) goes to
(log r, theta). Zooming about the centre becomes a shift along log r and rotation about the
centre a shift along theta, so the convolutions of the model see scale and rotation as
translations (the geometry behind the Fourier-Mellin transform and the primate retina's
foveal sampling). Output pixel (i, j) of an H x W image samples the input, bilinearly, at

    theta_i = 2 pi i / H                                   rows: angle, one full turn
    r_j     = r_min (r_max / r_min)^(j / (W - 1))          columns: log radius
    r_min = 0.5 px,  r_max = the inscribed circle's radius, (min(H, W) - 1) / 2: every sample is
    inside the image; the four corners outside the circle are dropped (black on fundus images)

The centre is oversampled and the rim undersampled (at r_max a turn has ~ 2 pi r_max input
pixels on H rows): a foveated resampling, NOT lossless. Rows wrap around in theta, but the
model's zero padding does not know that. Natural for RetinaMNIST (fundus images are discs about
the centre); a geometric control for BreastMNIST.

=== INPUT AND OUTPUT ===

The normalised batch in, the normalised batch out: (B, C, H, W) -> (B, C, H, W), channels
unchanged (gray is not applied), so the plain pretrained model sr_<bb> takes it as an image.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class LogPolarTransform:
    def __init__(self, r_min: float = 0.5):
        self.r_min = float(r_min)
        self._grid = {}

    def out_channels(self, in_channels: int = 3) -> int:
        return in_channels

    def grid(self, H: int, W: int, dtype, device) -> torch.Tensor:
        key = (H, W, dtype, device)
        if key not in self._grid:
            cy, cx = (H - 1) / 2, (W - 1) / 2
            r_max = min(cy, cx)
            theta = 2 * math.pi * torch.arange(H, dtype=torch.float64) / H
            r = self.r_min * (r_max / self.r_min) ** (torch.arange(W, dtype=torch.float64) / (W - 1))
            y = cy + r.view(1, -1) * torch.sin(theta).view(-1, 1)
            x = cx + r.view(1, -1) * torch.cos(theta).view(-1, 1)
            g = torch.stack([x / (W - 1) * 2 - 1, y / (H - 1) * 2 - 1], -1)   # align_corners=True
            self._grid[key] = g.unsqueeze(0).to(device=device, dtype=dtype)
        return self._grid[key]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        B, _, H, W = x.shape
        g = self.grid(H, W, x.dtype, x.device).expand(B, -1, -1, -1)
        return F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=True).contiguous()

    def __repr__(self):
        return f"LogPolarTransform(r_min={self.r_min})"
