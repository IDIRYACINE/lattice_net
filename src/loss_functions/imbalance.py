"""Class-imbalance losses.

Every loss takes (logits (B, C), target) where target is either class indices (B,) or a
soft/mixed label matrix (B, C), as the mixing arms produce. Class priors come from the
training split's class counts, which main.py reads before any sampler or wrapper touches
the dataset.

    ce        plain cross-entropy, no label smoothing
    wce       cross-entropy with normalised inverse-frequency class weights
              (the "sample weighting" of Scholz et al., MIDL 2024, eq. 6)
    focal     focal loss, gamma = 2 (Lin et al., ICCV 2017)
    la        logit-adjusted cross-entropy, tau = 1 (Menon et al., ICLR 2021): the loss sees
              logits + tau * log(prior), prediction uses the raw logits. At tau = 1 this is
              Balanced Softmax (Ren et al., NeurIPS 2020); `bsoftmax` is the same loss.
    ce_f1     CE + soft macro-F1 loss, equal weights (Scholz et al., MIDL 2024, sec. 3.1.2 and
              3.1.4; their best combination). Soft TP/FP/FN per class from the softmax
              probabilities over the batch, one-vs-rest.
    alpa      Asymmetric Loss with Pade Approximation (ALPA; "Taming the Tail", BMVC 2024):
              first-order Pade approximants of the two log terms inside an asymmetric
              focusing loss, alpha = 0.875, beta = 1.625, gamma_pos = 0, gamma_neg = 4.
              Single-label adaptation: y_hat = softmax probabilities, one-hot targets (as
              timm's AsymmetricLossSingleLabel does). The extra sample weight W_i of the paper
              is left at 1: its exponent is not given.
    alpa_log  the same loss with the exact log p and log(1 - p) in place of the Pade
              approximants, i.e. a single-label asymmetric loss with ALPA's alpha, beta and
              gammas. The control for ALPA's collapses: a saturated softmax gives the linear
              approximants no gradient, the exact logs keep one.

    ce_lin    CE + linear-grade term, for ordinal tasks whose classes are severity grades
              0..K-1 on one line (RetinaMNIST's diabetic-retinopathy grades): with the expected
              grade m = sum_k k p_k under the softmax, loss = CE + lam * 0.5 * (m - y)^2,
              lam = 0.2 -- the mean term of the mean-variance loss (Pan et al., CVPR 2018).
              Predicting grade 1 for a grade-4 image costs more than predicting 3, which plain
              CE does not see. The head stays a softmax, so AUC and BAcc are unchanged in kind.

Validation always uses plain cross-entropy on the raw logits; it is only logged, the
selection metric is AUC.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    if target.dim() == 2:
        return target.float()
    return F.one_hot(target.long(), num_classes).float()


def _prior(class_counts) -> torch.Tensor:
    c = torch.as_tensor(class_counts, dtype=torch.float32)
    if (c <= 0).any():
        raise ValueError(f"every class needs at least one training image: {c.tolist()}")
    return c / c.sum()


class SoftCrossEntropy(nn.Module):
    """CE for hard or soft targets, optionally class-weighted and on shifted logits."""

    def __init__(self, weight: torch.Tensor | None = None, logit_shift: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None, persistent=False)
        self.register_buffer("logit_shift", logit_shift if logit_shift is not None else None, persistent=False)

    def forward(self, logits, target):
        logits = logits.float()
        if self.logit_shift is not None:
            logits = logits + self.logit_shift
        y = _soft(target, logits.size(1))
        per_class = -y * F.log_softmax(logits, dim=1)
        if self.weight is not None:
            # normalised as nn.CrossEntropyLoss(weight=...) does: divide by the summed weight
            w = (y * self.weight).sum(1)
            return (per_class * self.weight).sum(1).sum() / w.sum().clamp_min(1e-12)
        return per_class.sum(1).mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), dim=1)
        y = _soft(target, logits.size(1))
        return (-y * (1 - logp.exp()) ** self.gamma * logp).sum(1).mean()


def soft_f1_loss(logits, target, eps: float = 1e-7):
    """1 - macro soft F1 over the batch (Scholz et al. 2024, eqs. 2-3)."""
    p = F.softmax(logits.float(), dim=1)
    y = _soft(target, logits.size(1))
    tp = (y * p).sum(0)
    fp = ((1 - y) * p).sum(0)
    fn = (y * (1 - p)).sum(0)
    f1 = 2 * tp / (2 * tp + fp + fn + eps)       # = 2PR / (P + R)
    return 1 - f1.mean()


class CEPlusSoftF1(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = SoftCrossEntropy()

    def forward(self, logits, target):
        return self.ce(logits, target) + soft_f1_loss(logits, target)


class ALPA(nn.Module):
    """ALPA, single-label: -sum_c [a y (1-p)^g+ P+(p) + b (1-y) p^g- P-(p)], batch mean.

    P+(p) = (a0 + a1 p) / (1 + b1 p) with a0 = -1.5, a1 = 1.5, b1 = 0  (approximates log p)
    P-(p) = (c0 + c1 (1-p)) / (1 + d1 (1-p)) with c0 = -1, c1 = 1, d1 = 0  (approximates log(1-p))

    exact_log=True uses log p and log(1-p) themselves (the `alpa_log` control).
    """

    def __init__(self, alpha=0.875, beta=1.625, gamma_pos=0.0, gamma_neg=4.0, exact_log=False):
        super().__init__()
        self.alpha, self.beta, self.gamma_pos, self.gamma_neg = alpha, beta, gamma_pos, gamma_neg
        self.exact_log = exact_log

    def forward(self, logits, target):
        p = F.softmax(logits.float(), dim=1)
        y = _soft(target, logits.size(1))
        if self.exact_log:
            pade_pos = F.log_softmax(logits.float(), dim=1)
            pade_neg = torch.log((1 - p).clamp_min(1e-12))
        else:
            pade_pos = (-1.5 + 1.5 * p) / (1 + 0.0 * p)
            pade_neg = (-1.0 + 1.0 * (1 - p)) / (1 + 0.0 * (1 - p))
        loss = (self.alpha * y * (1 - p) ** self.gamma_pos * pade_pos
                + self.beta * (1 - y) * p ** self.gamma_neg * pade_neg)
        return -loss.sum(1).mean()


class CELinearGrade(nn.Module):
    """CE + lam * 0.5 * (E[grade] - grade)^2; the target grade of a soft label is its mean."""

    def __init__(self, lam: float = 0.2):
        super().__init__()
        self.lam = lam
        self.ce = SoftCrossEntropy()

    def forward(self, logits, target):
        logits = logits.float()
        y = _soft(target, logits.size(1))
        k = torch.arange(logits.size(1), device=logits.device, dtype=logits.dtype)
        m = (F.softmax(logits, dim=1) * k).sum(1)
        return self.ce(logits, y) + self.lam * 0.5 * ((m - (y * k).sum(1)) ** 2).mean()


IMBALANCE_LOSSES = ("ce", "wce", "focal", "la", "bsoftmax", "ce_f1", "alpa", "alpa_log", "ce_lin")


def create_imbalance_loss(name: str, class_counts=None) -> tuple[nn.Module, nn.Module]:
    name = name.lower()
    needs_prior = name in ("wce", "la", "bsoftmax")
    if needs_prior and class_counts is None:
        raise ValueError(f"loss {name!r} needs the training class counts")
    if name == "ce":
        train = SoftCrossEntropy()
    elif name == "wce":
        prior = _prior(class_counts)
        w = 1.0 / prior
        train = SoftCrossEntropy(weight=w / w.sum() * len(w))
    elif name == "focal":
        train = FocalLoss(2.0)
    elif name in ("la", "bsoftmax"):
        train = SoftCrossEntropy(logit_shift=torch.log(_prior(class_counts)))
    elif name == "ce_f1":
        train = CEPlusSoftF1()
    elif name == "alpa":
        train = ALPA()
    elif name == "alpa_log":
        train = ALPA(exact_log=True)
    elif name == "ce_lin":
        train = CELinearGrade()
    else:
        raise ValueError(f"unknown imbalance loss {name!r}; expected one of {IMBALANCE_LOSSES}")
    return train, SoftCrossEntropy()
