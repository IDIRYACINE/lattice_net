"""In-memory cache wrapper for timm's ImageDataset.

Problem this solves:
    The `image_folder` dataset decodes each PNG from disk on every access, every
    epoch. For small MedMNIST-scale datasets that fit in RAM, this makes the CPU
    input pipeline the bottleneck (GPU sits ~20% utilised, waiting for data).

What it does:
    Caches the *decoded, pre-transform* image (and target) the first time each
    index is read. Subsequent epochs read from RAM instead of disk. The
    augmentation transform still runs fresh on every access, so randomness
    (hflip, random-erasing, etc.) is preserved across epochs -- only the
    decode/disk-read is eliminated.

Why pre-transform:
    timm's ImageDataset applies `self.transform` inside __getitem__. Caching the
    *output* of __getitem__ would freeze the augmentation, making every epoch see
    identical images. We instead intercept the underlying reader so the cached
    object is the raw PIL image, and re-run the transform each time.

Correctness with DataLoader workers:
    Each worker process gets its own copy of the dataset, so each worker builds
    its own cache of the indices it happens to draw. With a shuffling / weighted
    sampler every worker eventually caches most of the set. Memory cost is
    therefore up to ~num_workers x dataset-size in the worst case; for
    MedMNIST-224 (~2 GB decoded) on a 125 GB machine that is fine. If that ever
    matters, set --workers lower.

    HOW the worker gets that copy differs by platform, and it matters here.
    On Linux the DataLoader forks: the copy is free and this object is never
    serialised. On Windows and macOS it SPAWNS, which pickles the dataset into
    each worker -- see __getattr__ below for the consequence, and note that a
    spawned worker starts from the cache as it was when the epoch's workers were
    created. Without persistent workers that is an empty cache every epoch, so
    --cache-dataset buys nothing on those platforms unless it is paired with
    --use-multi-epochs-loader, which keeps the workers (and their caches) alive
    across epochs.

Preloading (preload()):
    Filled lazily, the cache still reads from disk for every (worker, image)
    pair the first time that worker is handed that image, so the first several
    epochs are markedly slower than the rest and each worker ends up with its own
    copy. preload() decodes the whole split once in the MAIN process, before the
    loader starts its workers. On Linux the forked workers then inherit the
    filled cache (copy-on-write; the pixel buffers live in PIL's C memory and are
    not touched by refcounting, so they stay shared): no disk reads after
    startup, one copy instead of num_workers. On spawn platforms the filled cache
    is pickled into each worker once, which is still no disk reads per epoch.
    Decoding runs on a thread pool; PIL releases the GIL while decoding PNGs.

Tensor cache (request_tensor_cache(), driver flag --cache-tensors):
    With the PNG decode gone, what a worker still pays per image is the PIL
    transform: crop+resample, flip, ToTensor, Normalize -- ~10 ms, i.e. the
    input pipeline is several times slower than the GPU on these models and
    the run is CPU-bound. When the transform is PROVABLY a no-op on the cached
    images (a full-frame crop at the target size, no jitter, no auto-augment,
    every image already at the target size) the whole thing collapses to:
    cached uint8 CHW tensor -> float/255 -> the flips -> Normalize. That is
    bit-identical to the PIL path:
      * skipping the crop/resample is exact (crop of the full frame; a resample
        at the same size is the identity, and Pillow short-circuits it anyway);
      * ToTensor is exactly uint8 -> to(float) -> div(255), which is what we do;
      * a flip commutes with ToTensor and Normalize (it is a permutation), and
        the decision is the same `torch.rand(1) < p` in the same order, so the
        flips per (worker, index) are the same for the same seed;
      * the Normalize object from the pipeline is applied as is;
      * with timm's prefetcher (the driver default) the CPU pipeline ends in
        MaybePILToTensor and the PrefetchLoader normalises on the device; the
        tensor path then returns the cached uint8 tensor itself, flipped -- the
        same tensor MaybePILToTensor builds from the PIL image;
      * timm inserts a ColorJitter(None, None, None, None) at color_jitter=0. It
        changes no pixel but draws torch.randperm(4) per image, so the tensor
        path draws the same randperm at the same point; otherwise every later
        flip decision would shift.
    The only randomness the PIL path consumed that we no longer consume is timm's
    RandomResizedCropAndInterpolation drawing from Python `random` for a crop
    that is fixed anyway; nothing downstream reads Python `random`.
    Anything else in the pipeline (ColorJitter, a real random crop, torchvision's
    RandomResizedCrop which draws from the TORCH generator, RandomErasing, ...)
    makes the wrapper REFUSE: it records the reason, keeps the PIL path, and the
    driver logs a warning. Results can therefore never change silently.
    The freeze happens when the loader assigns `.transform` (timm's create_loader
    does that before it builds the DataLoader, so before any worker is spawned).
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class InMemoryCache(Dataset):
    """Wrap a timm ImageDataset (or any dataset exposing a `.reader`) so the
    decoded image is cached in RAM after first read, while the transform stays
    live per access.
    """

    def __init__(self, dataset):
        self.dataset = dataset
        self._cache = {}

        # timm's ImageDataset structure: dataset.reader returns (img, target)
        # as the raw decoded PIL image before dataset.transform is applied.
        self.reader = getattr(dataset, 'reader', None)
        self.transform = getattr(dataset, 'transform', None)
        self.target_transform = getattr(dataset, 'target_transform', None)
        # Tensor cache state (see module docstring). _tensor_active is only ever
        # True after _try_freeze proved the current transform a no-op.
        self._tensor_requested = False
        self._tensor_active = False
        self._tensor_reason = 'not requested'
        self._flips = ()
        self._normalize = None
        if self.reader is None:
            raise AttributeError(
                "InMemoryCache expects a timm ImageDataset exposing `.reader`; "
                f"got {type(dataset).__name__} with no `.reader` attribute. "
                "Cache the reader-level output, not the transformed output."
            )

    def __len__(self):
        return len(self.dataset)

    def _decode(self, index):
        img, target = self.reader[index]
        # timm's reader returns the raw file object (an open BufferedReader),
        # NOT a decoded image. Decode it into an RGB PIL image fully in memory
        # so the cache holds a real image and the open fd is released. This
        # mirrors what timm's ImageDataset.__getitem__ does before transform:
        #   img = Image.open(...).convert('RGB')  (mode from reader.img_mode)
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        img = img.convert(getattr(self.reader, 'img_mode', None) or 'RGB')
        return img, target

    def preload(self, threads=None):
        """Decode every image into the cache now. Returns the number of images."""
        missing = [i for i in range(len(self)) if i not in self._cache]
        with ThreadPoolExecutor(max_workers=threads or min(16, os.cpu_count() or 1)) as pool:
            for i, item in zip(missing, pool.map(self._decode, missing)):
                self._cache[i] = item
        return len(self._cache)

    # ------------------------------------------------------------ tensor cache

    @property
    def tensor_cache_active(self) -> bool:
        return self.__dict__.get('_tensor_active', False)

    @property
    def tensor_cache_reason(self) -> str:
        return self.__dict__.get('_tensor_reason', '')

    def request_tensor_cache(self):
        """Ask for the tensor path. It engages only once a qualifying transform
        is assigned (now, if one already is; otherwise when the loader sets it)."""
        object.__setattr__(self, '_tensor_requested', True)
        self._try_freeze(self.__dict__.get('transform'))

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        # timm's create_loader assigns dataset.transform; re-decide on every
        # assignment so the decision always refers to the transform in force.
        if name == 'transform' and self.__dict__.get('_tensor_requested'):
            self._try_freeze(value)

    def _cached_hw(self):
        """(H, W) shared by every cached image, or a reason string."""
        if not self._cache:
            return None, 'cache is empty (preload() must run first)'
        hw = None
        for img, _ in self._cache.values():
            if isinstance(img, torch.Tensor):
                cur = (int(img.shape[-2]), int(img.shape[-1]))
                if img.ndim != 3 or img.shape[0] != 3 or img.dtype != torch.uint8:
                    return None, f'cached tensor is not uint8 CHW RGB: {tuple(img.shape)} {img.dtype}'
            else:
                if img.mode != 'RGB':
                    return None, f'cached image mode is {img.mode}, not RGB'
                cur = (img.size[1], img.size[0])
            if hw is None:
                hw = cur
            elif cur != hw:
                return None, f'cached images differ in size ({hw} vs {cur})'
        return hw, ''

    def _try_freeze(self, transform):
        hw, why = self._cached_hw()
        if hw is None:
            self._set_tensor_mode(False, why)
            return
        try:
            flips, normalize = _noop_spec(transform, hw)
        except ValueError as e:
            self._set_tensor_mode(False, str(e))
            return
        self._cache_as_tensors()
        object.__setattr__(self, '_flips', tuple(flips))
        object.__setattr__(self, '_normalize', normalize)
        self._set_tensor_mode(True, 'no-op crop at %dx%d, flips %s, %s' % (
            hw[0], hw[1], flips or 'none', 'uint8 for the prefetcher' if normalize is None else 'float+Normalize'))

    def _set_tensor_mode(self, active, reason):
        if not active and self.__dict__.get('_tensor_active'):
            self._cache_as_pil()          # a later, non-qualifying transform: back to PIL
        object.__setattr__(self, '_tensor_active', bool(active))
        object.__setattr__(self, '_tensor_reason', reason)

    def _cache_as_tensors(self):
        """PIL RGB -> uint8 CHW tensor, exactly ToTensor's first step (same memory)."""
        for i, (img, target) in self._cache.items():
            if isinstance(img, torch.Tensor):
                continue
            arr = np.array(img, dtype=np.uint8, copy=True)          # H, W, 3
            self._cache[i] = (torch.from_numpy(arr).permute(2, 0, 1).contiguous(), target)

    def _cache_as_pil(self):
        for i, (img, target) in self._cache.items():
            if isinstance(img, torch.Tensor):
                self._cache[i] = (Image.fromarray(img.permute(1, 2, 0).numpy(), 'RGB'), target)

    def __getitem__(self, index):
        cached = self._cache.get(index)
        if cached is None:
            cached = self._decode(index)
            self._cache[index] = cached
        img, target = cached

        if self._tensor_active and isinstance(img, torch.Tensor):
            # ToTensor's arithmetic on the cached uint8 tensor (a new tensor, so
            # the cache is never modified), then the flips with the same draws
            # torchvision would make, then the pipeline's own Normalize.
            x = img if self._normalize is None else img.to(dtype=torch.get_default_dtype()).div(255)
            for kind, p in self._flips:          # same draws, same order as the PIL pipeline
                if kind == 'cj':
                    torch.randperm(4)              # the no-op ColorJitter's draw
                elif torch.rand(1) < p:
                    x = x.flip(-1 if kind == 'h' else -2)
            if self._normalize is not None:
                x = self._normalize(x)
            elif x is img:
                x = img.clone()                    # never hand out the cached tensor itself
            if self.target_transform is not None:
                target = self.target_transform(target)
            return x, target

        # Re-run transforms every access so augmentation randomness is preserved.
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target

    # Forward attribute access (e.g. samples, targets, class_to_idx) to the
    # wrapped dataset so downstream code (weighted sampler) keeps working.
    def __getattr__(self, name):
        # __getattr__ fires only for attributes not found normally -- which
        # includes the window DURING UNPICKLING, before __dict__ has been
        # populated. A spawning DataLoader (Windows, macOS) pickles this object
        # into every worker, and pickle probes the half-built instance for
        # __setstate__ / __reduce_ex__ / __getstate__ on the way in. Those
        # probes land here with an empty __dict__.
        #
        # The protocol requires AttributeError for "no such attribute". Indexing
        # __dict__ directly raised KeyError instead, which pickle does not catch
        # -- so unpickling died with `KeyError: 'dataset'` in the worker and the
        # run aborted before the first batch. Forking platforms never serialise
        # the object, which is why this went unnoticed on Linux.
        try:
            dataset = self.__dict__['dataset']
        except KeyError:
            raise AttributeError(name) from None
        return getattr(dataset, name)


def _noop_spec(transform, hw):
    """Prove `transform` is [no-op geometry] + flips + ToTensor + Normalize on
    images of size hw=(H, W). Returns (flips, normalize) where flips is a list of
    ('h'|'v', p) or ('cj', 0) [a no-op ColorJitter that only consumes RNG] in
    pipeline order. Raises ValueError with the reason otherwise.
    Matching is by class name so it works across timm/torchvision versions."""
    ts = list(getattr(transform, 'transforms', None) or ())
    if not ts:
        raise ValueError(f'transform is not a Compose: {type(transform).__name__}')
    names = [type(x).__name__ for x in ts]
    i = 0
    first = ts[0]
    if names[0] == 'RandomResizedCropAndInterpolation':      # timm: draws from Python random
        scale, ratio = tuple(float(v) for v in first.scale), tuple(float(v) for v in first.ratio)
        if scale != (1.0, 1.0) or ratio != (1.0, 1.0):
            raise ValueError(f'random crop is not a no-op: scale={scale} ratio={ratio}')
        size = first.size if isinstance(first.size, (tuple, list)) else (first.size, first.size)
        if tuple(int(v) for v in size) != tuple(hw):
            raise ValueError(f'crop size {tuple(size)} differs from cached image size {hw}')
        i = 1
    elif names[0] == 'RandomResizedCrop':                      # torchvision: draws from the torch generator
        raise ValueError('torchvision RandomResizedCrop consumes the torch RNG; skipping it would shift the flip stream')
    elif names[0] == 'Resize':
        size = first.size
        ok = (isinstance(size, int) and hw[0] == hw[1] == size) or \
             (isinstance(size, (tuple, list)) and tuple(int(v) for v in size) == tuple(hw))
        if not ok:
            raise ValueError(f'Resize({size}) is not the identity on {hw}')
        i = 1
        if len(ts) > 1 and names[1] == 'CenterCrop':
            cs = ts[1].size
            cs = (cs, cs) if isinstance(cs, int) else tuple(int(v) for v in cs)
            if cs != tuple(hw):
                raise ValueError(f'CenterCrop({cs}) is not the identity on {hw}')
            i = 2
    else:
        raise ValueError(f'unsupported first transform {names[0]}')
    flips, seen_tensor, normalize, uint8_out = [], False, None, False
    for x, n in zip(ts[i:], names[i:]):
        if n == 'RandomHorizontalFlip' and not seen_tensor:
            flips.append(('h', float(x.p)))
        elif n == 'RandomVerticalFlip' and not seen_tensor:
            flips.append(('v', float(x.p)))
        elif n == 'ColorJitter' and not seen_tensor:
            if any(getattr(x, a, None) is not None for a in ('brightness', 'contrast', 'saturation', 'hue')):
                raise ValueError(f'ColorJitter is active: {x}')
            flips.append(('cj', 0.0))            # pixel no-op that still draws randperm(4)
        elif n in ('ToTensor', 'MaybeToTensor') and not seen_tensor:
            seen_tensor = True
        elif n in ('PILToTensor', 'MaybePILToTensor', 'ToNumpy') and not seen_tensor:
            # prefetcher mode: the pipeline ends in a uint8 CHW tensor and the
            # PrefetchLoader normalises on the device. Same tensor we cache.
            seen_tensor, uint8_out = True, True
        elif n == 'Normalize' and seen_tensor and normalize is None:
            normalize = x
        else:
            raise ValueError(f'unsupported transform {n} at position {names.index(n)}: {x}')
    if not seen_tensor or (normalize is None) != uint8_out:
        raise ValueError(f'expected ... ToTensor, Normalize (or a uint8 PILToTensor ending) at the end; got {names}')
    return flips, normalize
