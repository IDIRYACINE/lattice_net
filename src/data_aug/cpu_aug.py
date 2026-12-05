"""CPU-side training augmentation (--aug-device cpu, the default).

This is the pipeline every finished run in this repo used: timm's PIL
transform, built by timm's create_loader from the arguments below and run
inside the DataLoader workers:

    RandomResizedCropAndInterpolation(scale, ratio, interpolation)
    -> RandomHorizontalFlip(hflip) [-> RandomVerticalFlip(vflip)]
    -> ColorJitter(color_jitter) [or auto-augment]
    -> MaybePILToTensor            (prefetcher: normalised on the device)
       / ToTensor -> Normalize     (no prefetcher)
    [-> RandomErasing(re_prob)]

This module OWNS those parameters and nothing else: it hands them to
create_loader exactly as main.py used to, so the cpu path is byte-for-byte the
previous behaviour and stays comparable with finished runs. The counterpart,
gpu_aug.GpuAugment, exposes the same two members with a different split of
the work (a no-op loader transform plus a batch function on the device);
augment.build_augment picks one from --aug-device.
"""

from __future__ import annotations


class CpuAugment:
    device = 'cpu'
    batch_fn = None            # nothing to do on the device: the workers did it all

    def __init__(self, args, data_config, interpolation):
        self.no_aug = args.no_aug
        self.re_prob, self.re_mode, self.re_count, self.re_split = args.reprob, args.remode, args.recount, args.resplit
        self.scale, self.ratio = args.scale, args.ratio
        self.hflip, self.vflip = args.hflip, args.vflip
        self.color_jitter = args.color_jitter
        self.auto_augment = args.aa
        self.interpolation = interpolation
        self.mean, self.std = data_config['mean'], data_config['std']

    def loader_kwargs(self):
        """The augmentation-related kwargs of timm's create_loader, unchanged."""
        return dict(
            no_aug=self.no_aug,
            re_prob=self.re_prob, re_mode=self.re_mode, re_count=self.re_count, re_split=self.re_split,
            scale=self.scale, ratio=self.ratio, hflip=self.hflip, vflip=self.vflip,
            color_jitter=self.color_jitter, auto_augment=self.auto_augment,
            interpolation=self.interpolation, mean=self.mean, std=self.std,
        )

    def __repr__(self):
        return (f'CpuAugment(scale={tuple(self.scale)}, ratio={tuple(self.ratio)}, hflip={self.hflip}, '
                f'vflip={self.vflip}, color_jitter={self.color_jitter}, auto_augment={self.auto_augment}, '
                f're_prob={self.re_prob}, interpolation={self.interpolation!r}, no_aug={self.no_aug})')
