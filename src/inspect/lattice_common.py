#!/usr/bin/env python3
"""Shared definitions for the ConvLatticeNet paper scripts.

Every script that turns the per-sample dumps under patch/ into a number of the paper imports
its metric definitions from here, so the main tables, the controls, the qualitative figures and
the numbers quoted in the prose cannot drift apart:

  * binary AUPRC with the MINORITY test class as positive (BreastMNIST malignant,
    PneumoniaMNIST normal); macro AUPRC otherwise (tools/threshold_sweep._auc_ap);
  * the operating point tau of Eq. (1) tuned on validation balanced accuracy with the
    TRAINING-split class prior, read from the class folders under DATA_ROOT.

Also the writer for the generated number macros (tables/numbers_*.tex) used by the prose:
every value is written as \\ensuremath{...}, so \\N{key} works in text and in math.
"""
from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import threshold_sweep as ts  # noqa: E402

_lim = sys.maxsize
while True:                       # a multi-class y_prob row is far over csv's default field limit
    try:
        csv.field_size_limit(_lim)
        break
    except OverflowError:
        _lim //= 10

RESULTS = os.path.join(REPO, "patch")
PAPER = os.path.join(REPO, "paper")
TAB, ASSETS, AN = (os.path.join(PAPER, d) for d in ("tables", "assets", "analysis"))
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(REPO, "data"))
TAU_MAX = 3.0
SEEDS = (42, 123, 456, 789, 1337)


def data_dir(ds: str) -> str:
    """Image folder of a dataset key; derma_c is DermaMNIST on the lesion-grouped split."""
    return os.path.join(DATA_ROOT, "dermamnist_c_224" if ds == "derma_c" else f"{ds}mnist_224")


_PRIORS: dict = {}


def train_prior(ds: str, n_cls: int) -> np.ndarray:
    """Class frequencies of the training split, in ImageFolder (sorted folder) order."""
    if ds not in _PRIORS:
        root = os.path.join(data_dir(ds), "train")
        if not os.path.isdir(root):
            raise SystemExit(f"{root} missing: the training prior for logit adjustment is read from "
                             f"the class folders (set DATA_ROOT)")
        classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        assert len(classes) == n_cls, f"{ds}: {len(classes)} train folders, {n_cls} classes in the dumps"
        counts = np.array([len(os.listdir(os.path.join(root, c))) for c in classes], dtype=float)
        _PRIORS[ds] = counts / counts.sum()
    return _PRIORS[ds]


def train_counts(ds: str) -> np.ndarray:
    root = os.path.join(data_dir(ds), "train")
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    return np.array([len(os.listdir(os.path.join(root, c))) for c in classes])


def minority(y: np.ndarray, n_cls: int) -> int:
    return int(np.argmin(np.bincount(y, minlength=n_cls)))


def auc_auprc(y: np.ndarray, p: np.ndarray, n_cls: int) -> tuple[float, float]:
    auc, apr = ts._auc_ap(y, p, n_cls)
    if n_cls == 2:
        c = minority(y, 2)
        apr = average_precision_score(y == c, p[:, c])
    return auc, apr


def tuned(ds: str, yt, pt, yv, pv) -> tuple[float, np.ndarray]:
    """tau tuned on validation with the training prior, and the adjusted test predictions."""
    n = pt.shape[1]
    prior = train_prior(ds, n)
    # the folders' class order must be the dumps' class order (a swapped layout would silently tune
    # tau with the wrong prior): the majority training class must be the majority validation class
    assert int(np.argmax(prior)) == int(np.argmax(np.bincount(yv, minlength=n))), (
        f"{ds}: training-folder class order differs from the saved predictions "
        f"(DermaMNIST-C runs before 2026-12-05 need tools/prepare_dermamnist_c.py --legacy-order)")
    tau = ts._tune_tau(yv, pv, prior, n, TAU_MAX)
    return tau, ts._adjusted_pred(pt, prior, tau)


def load(ds: str, exp: str, root: str = RESULTS):
    """(y_test, p_test, y_val, p_val) of one run, or None if either dump is missing."""
    t = os.path.join(root, ds, f"{exp}_test", "confusion_matrix.csv")
    v = os.path.join(root, ds, f"{exp}_val", "confusion_matrix.csv")
    if not (os.path.exists(t) and os.path.exists(v)):
        return None
    yt, pt = ts._read(t)
    yv, pv = ts._read(v)
    if pt is None or pv is None:
        return None
    return yt, pt, yv, pv


# ---------------------------------------------------------------- number macros ---

def _m(s: str) -> str:
    return "\\ensuremath{" + s + "}"


def fnum(v: float, d: int) -> str:
    r = round(v, d)
    return _m(f"{0.0 if r == 0 else r:.{d}f}")


def fsigned(v: float, d: int) -> str:
    """+0.025 / -0.003 with a real minus sign; never -0.000."""
    r = round(v, d)
    if r == 0:
        return _m(f"{0.0:.{d}f}")
    return _m(("+" if r > 0 else "-") + f"{abs(r):.{d}f}")


def fpm(m: float, s: float, d: int) -> str:
    return _m(f"{round(m, d):.{d}f}\\pm{round(s, d):.{d}f}")


def fint(v: int) -> str:
    s = f"{int(v):,}".replace(",", "{,}")
    return _m(s)


def fp(p: float) -> str:
    if p < 0.001:
        return _m("<0.001")
    return _m(f"{p:.3f}")


def fci(lo: float, hi: float, d: int) -> str:
    def one(v):
        r = round(v, d)
        return f"{0.0:.{d}f}" if r == 0 else (("+" if r > 0 else "-") + f"{abs(r):.{d}f}")
    return _m(f"[{one(lo)},\\,{one(hi)}]")


class Numbers:
    """Collects key -> LaTeX text and writes \\expandafter\\def\\csname N@key\\endcsname{...}."""

    def __init__(self, source: str):
        self.source = source
        self.d: dict[str, str] = {}

    def put(self, key: str, text: str) -> None:
        assert key not in self.d or self.d[key] == text, f"number {key} set twice: {self.d[key]} / {text}"
        assert all(ch not in key for ch in "{}\\% #"), f"bad key {key!r}"
        self.d[key] = text

    def write(self, fname: str) -> str:
        path = os.path.join(TAB, fname)
        lines = [f"% GENERATED by {self.source} -- do not edit; every value here is computed from the runs.",
                 f"% {len(self.d)} numbers. Use \\N{{key}} in the prose."]
        for k in sorted(self.d):
            lines.append(f"\\expandafter\\def\\csname N@{k}\\endcsname{{{self.d[k]}}}")
        os.makedirs(TAB, exist_ok=True)
        with open(path, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        return path


def t_interval(d) -> tuple[float, float, float]:
    from scipy import stats as sps
    d = np.asarray(list(d), dtype=float)
    m = float(d.mean())
    if len(d) < 2:
        return m, math.nan, math.nan
    h = sps.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return m, m - h, m + h
