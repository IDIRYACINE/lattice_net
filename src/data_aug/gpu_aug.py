"""GPU-side training augmentation (--aug-device gpu).

A batched re-implementation of the timm/torchvision CPU pipeline the drivers use:

    RandomResizedCropAndInterpolation -> RandomHorizontalFlip -> ColorJitter -> Normalize

applied to a whole batch on the device, after the PrefetchLoader has delivered it
as float in [0, 1] (the train loader is built with mean=0, std=1 for this; the
GPU augmenter applies the real mean/std at the end). The CPU workers are left
with a no-op transform, so the input pipeline stops being the bottleneck.

=== NOT BIT-IDENTICAL TO THE CPU PATH ===

Same distributions, different arithmetic: the crop is resampled by
F.grid_sample (bicubic, no antialiasing; crops here are always upscaled or
same-size, so antialiasing would not apply anyway) instead of Pillow, and the
colour ops run in float32 instead of Pillow's 8-bit blends. A run under
--aug-device gpu is therefore a DIFFERENT EXPERIMENT from one under cpu and
must not be mixed with finished CPU runs of the same dataset. Use it only for
datasets with no finished runs, keep it fixed for every arm of that dataset,
and say so in the paper.

=== DETERMINISM ===

Every random draw comes from one CPU torch.Generator seeded with the run seed,
consumed in batch order. The augmentation of a given (seed, batch index) is
therefore the same for every model and independent of the number of loader
workers -- which the CPU path cannot offer. On --resume, main.py fast-forwards
the generator by the batches already trained (draw() once per past batch), so a
resumed run draws exactly what an uninterrupted one would.

=== WHAT IS REPRODUCED ===

Crop parameters: timm's RandomResizedCropAndInterpolation.get_params exactly
(10 attempts at area ~ U(scale) x img area, aspect ~ exp U(log ratio), then the
same centre-crop fallback). Flip: per-sample Bernoulli(hflip), folded into the
sampling grid. ColorJitter(brightness, contrast, saturation): torchvision's
factor ranges and float-tensor formulas (blend with black, with the mean of the
grayscale image, with the grayscale image), in a random order per sample; hue
is not supported (timm passes a 3-tuple for a scalar --color-jitter, so hue is
off in every config of this repo).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_GRAY = (0.2989, 0.587, 0.114)      # torchvision rgb_to_grayscale weights


def _range(v, name):
    """torchvision ColorJitter._check_input for a scalar: [max(0, 1-v), 1+v], None if v == 0."""
    v = float(v)
    if v < 0:
        raise ValueError(f'{name} must be non-negative, got {v}')
    if v == 0:
        return None
    return (max(0.0, 1.0 - v), 1.0 + v)


class GpuAugment:
    def __init__(self, size, scale, ratio, hflip, color_jitter, mean, std, seed, interpolation='bicubic'):
        self.size = (int(size), int(size)) if isinstance(size, int) else (int(size[-2]), int(size[-1]))
        self.scale = (float(scale[0]), float(scale[1]))
        self.ratio = (float(ratio[0]), float(ratio[1]))
        self.hflip = float(hflip)
        cj = (color_jitter,) * 3 if isinstance(color_jitter, (int, float)) else tuple(color_jitter)
        if len(cj) == 4 and float(cj[3]) != 0:
            raise ValueError('hue jitter is not supported on the GPU path')
        self.brightness, self.contrast, self.saturation = (_range(cj[0], 'brightness'),
                                                           _range(cj[1], 'contrast'),
                                                           _range(cj[2], 'saturation'))
        self.ops = [k for k, r in (('b', self.brightness), ('c', self.contrast), ('s', self.saturation)) if r]
        if interpolation not in ('bicubic', 'bilinear'):
            raise ValueError(f'interpolation {interpolation!r}: the GPU path resamples with bicubic or bilinear')
        self.mode = interpolation
        self.gen = torch.Generator().manual_seed(int(seed))
        # Constant buffers live wherever the batches are; moved once, on first use.
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)
        self.gray = torch.tensor(_GRAY, dtype=torch.float32).view(1, 3, 1, 1)

    device = 'gpu'

    def loader_kwargs(self):
        """A no-op loader transform: full-frame crop at the target size, no flip, no
        jitter, and mean 0 / std 1 so the PrefetchLoader delivers float in [0, 1]."""
        return dict(
            no_aug=False, re_prob=0.0, re_mode='const', re_count=1, re_split=False,
            scale=(1.0, 1.0), ratio=(1.0, 1.0), hflip=0.0, vflip=0.0, color_jitter=0.0,
            auto_augment=None, interpolation=self.mode, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0),
        )

    @property
    def batch_fn(self):
        return self

    # ------------------------------------------------------------- randomness
    def _u(self, lo, hi):
        return lo + (hi - lo) * torch.rand((), generator=self.gen).item()

    def _crop_params(self, H, W):
        """One (i, j, h, w), exactly timm's RandomResizedCropAndInterpolation.get_params."""
        area = H * W
        for _ in range(10):
            target_area = area * self._u(*self.scale)
            log_ratio = (math.log(self.ratio[0]), math.log(self.ratio[1]))
            aspect = math.exp(self._u(*log_ratio))
            w = int(round(math.sqrt(target_area * aspect)))
            h = int(round(math.sqrt(target_area / aspect)))
            if w <= W and h <= H:
                i = int(torch.randint(0, H - h + 1, (), generator=self.gen))
                j = int(torch.randint(0, W - w + 1, (), generator=self.gen))
                return i, j, h, w
        in_ratio = W / H
        if in_ratio < min(self.ratio):
            w = W
            h = int(round(w / min(self.ratio)))
        elif in_ratio > max(self.ratio):
            h = H
            w = int(round(h * max(self.ratio)))
        else:
            w, h = W, H
        return (H - h) // 2, (W - w) // 2, h, w

    def draw(self, B, H, W):
        """All parameters for a batch, as CPU tensors (also what a test inspects)."""
        boxes = torch.tensor([self._crop_params(H, W) for _ in range(B)], dtype=torch.float32)  # B x (i, j, h, w)
        flip = torch.rand(B, generator=self.gen) < self.hflip
        factors = {k: torch.empty(B).uniform_(*r, generator=self.gen)
                   for k, r in (('b', self.brightness), ('c', self.contrast), ('s', self.saturation)) if r}
        order = torch.stack([torch.randperm(len(self.ops), generator=self.gen) for _ in range(B)]) \
            if self.ops else torch.zeros(B, 0, dtype=torch.long)
        return boxes, flip, factors, order

    # --------------------------------------------------------------- the ops
    def _crop_flip(self, x, boxes, flip):
        B, _, H, W = x.shape
        i, j, h, w = boxes.unbind(1)
        sx = (w / W) * torch.where(flip, -1.0, 1.0)         # a flip is a mirrored sampling grid
        sy = h / H
        tx = (2 * j + w) / W - 1
        ty = (2 * i + h) / H - 1
        zero = torch.zeros_like(sx)
        theta = torch.stack([torch.stack([sx, zero, tx], 1), torch.stack([zero, sy, ty], 1)], 1).to(x.device)
        grid = F.affine_grid(theta, (B, 3, self.size[0], self.size[1]), align_corners=False)
        return F.grid_sample(x, grid, mode=self.mode, padding_mode='border', align_corners=False).clamp_(0, 1)

    def _gray(self, x):
        return (x * self.gray).sum(1, keepdim=True)

    def _jitter(self, x, factors, order):
        if not self.ops:
            return x
        B = x.shape[0]
        for k in range(len(self.ops)):
            op_of_sample = order[:, k]                               # index into self.ops, per sample
            for idx, name in enumerate(self.ops):
                mask = (op_of_sample == idx).to(x.device)
                if not bool(mask.any()):
                    continue
                f = factors[name].to(x.device).view(B, 1, 1, 1)
                if name == 'b':
                    y = (x * f).clamp(0, 1)
                elif name == 'c':
                    m = self._gray(x).mean(dim=(1, 2, 3), keepdim=True)
                    y = (f * x + (1 - f) * m).clamp(0, 1)
                else:
                    y = (f * x + (1 - f) * self._gray(x)).clamp(0, 1)
                x = torch.where(mask.view(B, 1, 1, 1), y, x)
        return x

    def __call__(self, x):
        """x: (B, 3, H, W) float in [0, 1] on the device. Returns the normalised, augmented batch."""
        if x.dtype != torch.float32:
            x = x.float()
        if self.mean.device != x.device:
            self.mean, self.std, self.gray = self.mean.to(x.device), self.std.to(x.device), self.gray.to(x.device)
        B, _, H, W = x.shape
        boxes, flip, factors, order = self.draw(B, H, W)
        x = self._crop_flip(x, boxes, flip)
        x = self._jitter(x, factors, order)
        return (x - self.mean) / self.std

    def __repr__(self):
        return (f'GpuAugment(size={self.size}, scale={self.scale}, ratio={self.ratio}, hflip={self.hflip}, '
                f'brightness={self.brightness}, contrast={self.contrast}, saturation={self.saturation}, '
                f'mode={self.mode})')
