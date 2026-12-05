"""Class-balanced sampling and imbalance-aware mixing.

ClassBalancedView
    A dataset view that ignores the index it is asked for and returns an image drawn
    class-uniformly (pick a class uniformly, then one of its images uniformly), with
    replacement. Wrapped around the training set, a plain shuffling loader then delivers
    class-balanced batches, the same distribution as a WeightedRandomSampler in 'balance'
    mode. It exists because --sampler-weight-class cannot work with this timm: create_loader
    takes no sampler, and a DataLoader refuses a sampler assigned after construction.
    Draws use Python's `random`, which seed_worker seeds per loader worker (and main.py per
    epoch in the main process), so a (seed, workers) pair is reproducible.

BatchMixer (applied to each training batch after augmentation, targets become soft)
    mixup     Zhang et al., ICLR 2018: lam ~ Beta(a, a), partner = the batch shuffled.
    balanced  Balanced-MixUp, Galdran et al., MICCAI 2021: lam ~ Beta(a, 1), partner = a batch
              from a class-balanced loader; x = (1 - lam) x_instance + lam x_balanced, and the
              same for the one-hot labels (their train_lt_mxp.py, lines 127-136).
    remix     Remix, Chou et al., ECCV-W 2020: lam ~ Beta(a, a), partner = the batch shuffled;
              the label weight moves to the minority image when n_i / n_j >= kappa and
              lam < tau (and symmetrically), kappa = 3, tau = 0.5.
One lam per batch for mixup and balanced (as both reference implementations draw it), one
per pair for remix's label rule on a shared image lam. Draws come from a CPU generator
seeded by --seed, so they are the same for every model at a seed.
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

DEFAULT_ALPHA = {"mixup": 0.2, "balanced": 0.1, "remix": 1.0}


class ClassBalancedView(Dataset):
    def __init__(self, dataset, labels):
        labels = np.asarray(labels)
        self.dataset = dataset
        self.by_class = [np.flatnonzero(labels == c) for c in range(int(labels.max()) + 1)]
        if any(len(ix) == 0 for ix in self.by_class):
            raise ValueError("ClassBalancedView: a class has no training images")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        members = self.by_class[random.randrange(len(self.by_class))]
        return self.dataset[int(members[random.randrange(len(members))])]

    # timm's create_loader assigns .transform on the dataset it is given: pass it through, so
    # the wrapped dataset (and InMemoryCache's tensor-cache decision) sees it.
    def __setattr__(self, name, value):
        if name in ("transform", "target_transform") and "dataset" in self.__dict__:
            setattr(self.__dict__["dataset"], name, value)
        else:
            super().__setattr__(name, value)

    def __getattr__(self, name):
        # AttributeError (not KeyError) while unpickling in a spawned worker; see InMemoryCache
        try:
            dataset = self.__dict__["dataset"]
        except KeyError:
            raise AttributeError(name) from None
        return getattr(dataset, name)


class _Forever:
    def __init__(self, loader):
        self.loader, self.it = loader, None

    def next(self):
        if self.it is None:
            self.it = iter(self.loader)
        try:
            return next(self.it)
        except StopIteration:
            self.it = iter(self.loader)
            return next(self.it)


class BatchMixer:
    def __init__(self, mode, num_classes, seed, alpha=None, class_counts=None,
                 partner_loader=None, batch_aug=None, kappa=3.0, tau=0.5):
        if mode not in DEFAULT_ALPHA:
            raise ValueError(f"mix mode {mode!r}: expected one of {tuple(DEFAULT_ALPHA)}")
        if mode == "balanced" and partner_loader is None:
            raise ValueError("balanced mixing needs a class-balanced partner loader")
        if mode == "remix" and class_counts is None:
            raise ValueError("remix needs the training class counts")
        self.mode, self.num_classes = mode, num_classes
        self.alpha = DEFAULT_ALPHA[mode] if alpha is None else float(alpha)
        self.gen = torch.Generator().manual_seed(int(seed) + 7919)
        self.partner = _Forever(partner_loader) if partner_loader is not None else None
        self.batch_aug = batch_aug
        self.counts = None if class_counts is None else torch.as_tensor(class_counts, dtype=torch.float32)
        self.kappa, self.tau = kappa, tau

    def __repr__(self):
        return f"BatchMixer(mode={self.mode}, alpha={self.alpha})"

    def _beta(self, a, b, n=1):
        # Beta(a, b) = Ga / (Ga + Gb), drawn through the seeded generator
        ga = torch._standard_gamma(torch.full((n,), float(a)), generator=self.gen)
        gb = torch._standard_gamma(torch.full((n,), float(b)), generator=self.gen)
        return ga / (ga + gb)

    def _perm(self, n):
        return torch.randperm(n, generator=self.gen)

    def __call__(self, x, target):
        y = F.one_hot(target.long(), self.num_classes).float()
        B = x.size(0)
        if self.mode == "mixup":
            lam = self._beta(self.alpha, self.alpha).item()
            j = self._perm(B).to(x.device)
            return lam * x + (1 - lam) * x[j], lam * y + (1 - lam) * y[j]

        if self.mode == "balanced":
            xb, tb = self.partner.next()
            xb, tb = xb.to(x.device, non_blocking=True), tb.to(x.device, non_blocking=True)
            if xb.is_cuda:
                # the prefetcher's side-stream copy: same guard as train_one_epoch's input
                xb.record_stream(torch.cuda.current_stream())
                tb.record_stream(torch.cuda.current_stream())
            if self.batch_aug is not None:
                xb = self.batch_aug(xb)
            n = min(B, xb.size(0))
            x, y, xb = x[:n], y[:n], xb[:n]
            yb = F.one_hot(tb[:n].long(), self.num_classes).float()
            lam = self._beta(self.alpha, 1.0).item()
            return (1 - lam) * x + lam * xb, (1 - lam) * y + lam * yb

        # remix
        lam = self._beta(self.alpha, self.alpha).item()
        j = self._perm(B).to(x.device)
        counts = self.counts.to(x.device)
        ratio = counts[target.long()] / counts[target[j].long()]      # n_i / n_j
        lam_y = torch.full((B,), lam, device=x.device)
        lam_y[(ratio >= self.kappa) & (lam < self.tau)] = 0.0
        lam_y[(ratio <= 1 / self.kappa) & (1 - lam < self.tau)] = 1.0
        lam_y = lam_y[:, None]
        return lam * x + (1 - lam) * x[j], lam_y * y + (1 - lam_y) * y[j]
