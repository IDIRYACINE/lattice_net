#!/usr/bin/env python3
"""Choose the operating point on validation by logit adjustment, apply it to test.

Why logit adjustment and not a threshold. A threshold is a binary idea; it does
not extend to RetinaMNIST's five grades. Logit adjustment (Menon et al., ICLR
2021, "Long-tail learning via logit adjustment") does: subtract tau * log(prior)
from every class score before the argmax. It is Bayes-optimal for balanced
error under label shift, and for two classes it reduces to a threshold on the
positive-class probability, so nothing is lost on BreastMNIST. One mechanism,
both benchmarks, the same tau tuned on validation and applied unchanged.

Why the tuning matters. Every hard-prediction metric in the run summaries is
an argmax, i.e. tau = 0. Under an asymmetric loss that is not where the model
is calibrated -- an earlier run read balanced accuracy 0.500 at AUC 0.80, and
a later one showed a "minority-class advantage" that vanished the moment the
threshold was tuned. Rajaraman et al. (PLOS One 2022) report the same effect
on chest X-ray and fundus. Never report a tau=0 metric on its own again.

Metrics reported on test, following the European Radiology (2024) checklist
for imbalanced medical classification:
  AUC        threshold-free ranking (one-vs-rest macro for multi-class)
  AUPRC      macro average precision; less optimistic than AUC under imbalance
  bal.Brier  Brier score averaged per class then over classes, so the minority
             class counts as much as the majority -- the calibration number
  bacc       balanced accuracy at tau=0 (plain argmax) and at the tuned tau

Usage
-----
    python tools/threshold_sweep.py output/train/patch/breast
    python tools/threshold_sweep.py output/train/patch/retina --tau-max 4

Expects, per model, <exp>_test and <exp>_val directories each holding a
confusion_matrix.csv with a `y_prob` column (positive-class probability for two
classes, the full probability row otherwise). Runs that predate the column are
reported as such. With no validation dump the tau is chosen on test and
labelled ORACLE: an upper bound, not a result.

The class prior is estimated from the VALIDATION labels because training
labels are not dumped. Splits are stratified, so this tracks the training prior
closely; it is stated here so nobody mistakes it for the training prior.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-9
# Raise the CSV field limit: a multi-class y_prob row is far over the 128 KiB
# default. sys.maxsize overflows on Windows, where a C long is 32-bit, so step
# down until the platform accepts the value.
_lim = sys.maxsize
while True:
    try:
        csv.field_size_limit(_lim)
        break
    except OverflowError:
        _lim //= 10


# ----------------------------------------------------------------- reading ---

def _read(path):
    """Return (y_true[N], probs[N,C]) or (y_true, None) for a pre-y_prob run."""
    with open(path) as fh:
        row = list(csv.DictReader(fh))[-1]
    y = np.asarray(ast.literal_eval(row["eval_y_true"]), dtype=int)
    raw = row.get("eval_y_prob") or row.get("y_prob")
    if not raw:
        return y, None
    p = np.asarray(json.loads(raw) if raw.strip().startswith("[") else ast.literal_eval(raw), dtype=float)
    if p.ndim == 1:                       # binary dump: P(class 1)
        p = np.stack([1.0 - p, p], axis=1)
    return y, p


# ----------------------------------------------------------------- metrics ---

def _bacc(y, pred, n_cls):
    rec = [(pred[y == c] == c).mean() if (y == c).any() else np.nan for c in range(n_cls)]
    return float(np.nanmean(rec)), rec


def _adjusted_pred(p, prior, tau):
    return np.argmax(np.log(p + EPS) - tau * np.log(prior + EPS), axis=1)


def _tune_tau(y, p, prior, n_cls, tau_max, step=0.05):
    grid = np.arange(0.0, tau_max + 1e-9, step)
    best = max(grid, key=lambda t: _bacc(y, _adjusted_pred(p, prior, t), n_cls)[0])
    return float(best)


def _balanced_brier(y, p, n_cls):
    onehot = np.eye(n_cls)[y]
    per_sample = ((p - onehot) ** 2).sum(axis=1)
    per_class = [per_sample[y == c].mean() for c in range(n_cls) if (y == c).any()]
    return float(np.mean(per_class))


def _auc_ap(y, p, n_cls):
    if n_cls == 2:
        return roc_auc_score(y, p[:, 1]), average_precision_score(y, p[:, 1])
    present = np.unique(y)
    if len(present) < n_cls:              # sklearn needs every class present for ovr
        p = p[:, present] / p[:, present].sum(axis=1, keepdims=True)
        y = np.searchsorted(present, y)
        n_cls = len(present)
    onehot = np.eye(n_cls)[y]
    return (roc_auc_score(y, p, multi_class="ovr", average="macro"),
            average_precision_score(onehot, p, average="macro"))


def _implied_threshold(prior, tau):
    """Binary only: the P(class 1) cut that the adjusted argmax is equivalent to."""
    ratio = (prior[0] / prior[1]) ** tau
    return 1.0 / (1.0 + 1.0 / ratio) if ratio > 0 else 0.5


# -------------------------------------------------------------------- main ---

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="directory holding <exp>_test / <exp>_val subdirectories")
    ap.add_argument("--tau-max", type=float, default=3.0, help="upper end of the tau grid (default 3)")
    args = ap.parse_args()

    exps = sorted({d[:-5] for d in os.listdir(args.root) if d.endswith("_test")})
    if not exps:
        print(f"no *_test directories under {args.root}", file=sys.stderr)
        return 1

    hdr = (f"{'model':<24}{'AUC':>7}{'AUPRC':>7}{'bBrier':>8}{'tau':>6}{'src':>8}"
           f"{'bacc@0':>8}{'bacc@tau':>9}{'per-class recall @tau':>24}")
    print(hdr)
    print("-" * len(hdr))
    groups: dict[str, list] = {}

    for exp in exps:
        tpath = os.path.join(args.root, f"{exp}_test", "confusion_matrix.csv")
        if not os.path.exists(tpath):
            continue
        yt, pt = _read(tpath)
        if pt is None:
            print(f"{exp:<24}{'':>28}{'no y_prob':>8}   run predates the score dump; rerun to compare")
            continue
        n_cls = pt.shape[1]

        vpath = os.path.join(args.root, f"{exp}_val", "confusion_matrix.csv")
        if os.path.exists(vpath):
            yv, pv = _read(vpath)
            if pv is None:
                tau, src, prior = 0.0, "no val", np.bincount(yt, minlength=n_cls) / len(yt)
            else:
                prior = np.bincount(yv, minlength=n_cls) / len(yv)
                tau, src = _tune_tau(yv, pv, prior, n_cls, args.tau_max), "val"
        else:
            prior = np.bincount(yt, minlength=n_cls) / len(yt)
            tau, src = _tune_tau(yt, pt, prior, n_cls, args.tau_max), "ORACLE"

        auc, apr = _auc_ap(yt, pt, n_cls)
        bb = _balanced_brier(yt, pt, n_cls)
        b0, _ = _bacc(yt, np.argmax(pt, axis=1), n_cls)
        bt, rec = _bacc(yt, _adjusted_pred(pt, prior, tau), n_cls)
        rec_s = " ".join(f"{r:.2f}" for r in rec)
        thr = f"  (thr {_implied_threshold(prior, tau):.3f})" if n_cls == 2 else ""

        print(f"{exp:<24}{auc:>7.3f}{apr:>7.3f}{bb:>8.3f}{tau:>6.2f}{src:>8}"
              f"{b0:>8.3f}{bt:>9.3f}   {rec_s}{thr}")
        groups.setdefault(re.sub(r"_s\d+", "", exp), []).append((auc, apr, bb, b0, bt))

    multi = {k: v for k, v in groups.items() if len(v) > 1}
    if multi:
        print(f"\nacross seeds -- mean and half-range, n seeds in brackets")
        print(f"{'model':<24}{'AUC':>15}{'AUPRC':>15}{'bBrier':>15}{'bacc@0':>15}{'bacc@tau':>15}")
        for k, v in sorted(multi.items()):
            cells = []
            for idx in range(5):
                col = [row[idx] for row in v]
                cells.append(f"{np.mean(col):.3f}+-{(max(col) - min(col)) / 2:.3f}")
            print(f"{k + f' [{len(v)}]':<24}" + "".join(f"{c:>15}" for c in cells))
        print("half-range is the spread between seeds, NOT a confidence interval.")
        print("A gap smaller than the half-range did not survive a reseed.")

    print("\nbacc@0 is the plain argmax. bacc@tau is after logit adjustment with tau tuned on validation.")
    print("Lower balanced Brier is better. Per-class recall is listed in class-index order.")
    print("src=val    tau tuned on validation, applied unchanged -- a real number.")
    print("src=ORACLE no validation dump, tau chosen on test -- an UPPER BOUND, not a result.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
