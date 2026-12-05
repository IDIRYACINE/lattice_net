#!/usr/bin/env python3
"""Reviewer-requested numbers for the ConvLatticeNet paper, computed from the saved predictions.

    <venv>/bin/python src/inspect/lattice_revision_stats.py [--data-root ./data] [--boot 2000]

Reads the same per-sample dumps as make_lattice_tables.py
    patch/<ds>/<ds>_<model>_s<seed>_{test,val}/confusion_matrix.csv
and, when present, the cross-entropy control runs (./lattice_followup.sh ce)
    patch/<ds>/<ds>_<model>_ce_s<seed>_{test,val}/confusion_matrix.csv

and writes <paper>/analysis/revision_runs.csv, revision_stats.md and reliability_<ds>.csv:

  1. binary AUPRC with the MINORITY class as positive (BreastMNIST malignant, PneumoniaMNIST normal);
  2. tau=0 (plain argmax) balanced accuracy next to tuned tau, and tau tuned with the TRAINING
     prior (class counts read from <data-root>/<ds>mnist_224/train/<class>/) instead of the
     validation prior used in the paper;
  3. expected calibration error (top-label, 15 equal-width bins) and the reliability-diagram
     bins of conv_base / conv_lattice pooled over seeds;
  4. quadratic weighted kappa on RetinaMNIST at the argmax and at tuned tau;
  5. per-dataset 95% bootstrap intervals of the paired conv_lattice - conv_base difference in
     AUC and AUPRC: test images resampled with replacement within each class, the same indices
     for both models and all seeds, difference averaged over the seeds;
  6. the cross-entropy control (if run): ASL minus CE per model, and conv_lattice - conv_base
     under CE, paired on (dataset, seed).

The pooled random-effects estimate (reviewer: replace the 30-pair Wilcoxon) needs only
analysis/all_runs.csv; see lattice_mixed_effects.py.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import threshold_sweep as ts  # noqa: E402

csv.field_size_limit(2**31 - 1)

RESULTS = os.path.join(REPO, "patch")
AN = os.path.join(REPO, "paper", "analysis")
DATASETS = ("derma", "breast", "pneumonia", "organs", "retina", "blood")
SEEDS = (42, 123, 456, 789, 1337)
MODELS = ("conv_base", "conv_lattice", "shufflenet_v2_x05", "squeezenet1_1", "mobilenetv3_small")
CE_MODELS = ("conv_base", "conv_lattice")
TAU_MAX = 3.0
N_BINS = 15


def train_prior(data_root: str, ds: str, n_cls: int) -> np.ndarray | None:
    """Class counts of the training split in ImageFolder (sorted folder) order."""
    root = os.path.join(data_root, f"{ds}mnist_224", "train")
    if not os.path.isdir(root):
        return None
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if len(classes) != n_cls:
        raise SystemExit(f"{ds}: {len(classes)} train folders, {n_cls} classes in the dumps")
    counts = np.array([len(os.listdir(os.path.join(root, c))) for c in classes], dtype=float)
    return counts / counts.sum()


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> tuple[float, np.ndarray]:
    """Top-label ECE and the per-bin (count, mean confidence, accuracy) rows."""
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows, total = [], 0.0
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        if n:
            gap = abs(conf[m].mean() - correct[m].mean())
            total += n / len(y) * gap
            rows.append((b, n, conf[m].mean(), correct[m].mean()))
        else:
            rows.append((b, 0, np.nan, np.nan))
    return float(total), np.array(rows, dtype=float)


def load(ds: str, exp: str):
    t = os.path.join(RESULTS, ds, f"{exp}_test", "confusion_matrix.csv")
    v = os.path.join(RESULTS, ds, f"{exp}_val", "confusion_matrix.csv")
    if not (os.path.exists(t) and os.path.exists(v)):
        return None
    yt, pt = ts._read(t)
    yv, pv = ts._read(v)
    if pt is None or pv is None:
        return None
    return yt, pt, yv, pv


def run_metrics(ds, model, seed, tag, yt, pt, yv, pv, prior_train):
    n = pt.shape[1]
    prior_val = np.bincount(yv, minlength=n) / len(yv)
    auc, apr = ts._auc_ap(yt, pt, n)
    tau_v = ts._tune_tau(yv, pv, prior_val, n, TAU_MAX)
    row = dict(dataset=ds, model=model, seed=seed, loss=tag, auc=auc, auprc=apr,
               bacc_argmax=100 * ts._bacc(yt, pt.argmax(1), n)[0],
               tau_val_prior=tau_v,
               bacc_tau_val_prior=100 * ts._bacc(yt, ts._adjusted_pred(pt, prior_val, tau_v), n)[0],
               bal_brier=ts._balanced_brier(yt, pt, n))
    row["ece"], _ = ece(yt, pt)
    if n == 2:
        minority = int(np.argmin(np.bincount(yt, minlength=2)))
        row["minority_index"] = minority
        row["auprc_minority"] = average_precision_score(yt == minority, pt[:, minority])
    if prior_train is not None:
        tau_t = ts._tune_tau(yv, pv, prior_train, n, TAU_MAX)
        row["tau_train_prior"] = tau_t
        row["bacc_tau_train_prior"] = 100 * ts._bacc(yt, ts._adjusted_pred(pt, prior_train, tau_t), n)[0]
    if ds == "retina":
        row["qwk_argmax"] = cohen_kappa_score(yt, pt.argmax(1), weights="quadratic")
        row["qwk_tau"] = cohen_kappa_score(yt, ts._adjusted_pred(pt, prior_val, tau_v), weights="quadratic")
    return row


def paired_bootstrap(yt, pa_list, pb_list, n_boot, rng):
    """95% CI of mean_seeds[metric(a) - metric(b)], stratified resampling of test images."""
    n = pa_list[0].shape[1]
    by_class = [np.flatnonzero(yt == c) for c in range(n)]
    out = {"auc": [], "auprc": []}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by_class if len(ix)])
        y = yt[idx]
        da, dp = [], []
        for pa, pb in zip(pa_list, pb_list):
            a_auc, a_ap = ts._auc_ap(y, pa[idx], n)
            b_auc, b_ap = ts._auc_ap(y, pb[idx], n)
            da.append(a_auc - b_auc)
            dp.append(a_ap - b_ap)
        out["auc"].append(np.mean(da))
        out["auprc"].append(np.mean(dp))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


def mean_sd(v):
    v = np.asarray([x for x in v if x == x], dtype=float)
    if not len(v):
        return "n/a"
    return f"{v.mean():.3f}±{v.std(ddof=1) if len(v) > 1 else 0:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.join(REPO, "data"))
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(AN, exist_ok=True)
    rng = np.random.default_rng(0)

    rows, md = [], ["# Revision statistics (ConvLatticeNet)", ""]
    for ds in DATASETS:
        runs = {}
        for model in MODELS:
            for seed in SEEDS:
                if (r := load(ds, f"{ds}_{model}_s{seed}")) is not None:
                    runs[(model, "asl", seed)] = r
        for model in CE_MODELS:
            for seed in SEEDS:
                if (r := load(ds, f"{ds}_{model}_ce_s{seed}")) is not None:
                    runs[(model, "ce", seed)] = r
        if not runs:
            md += [f"## {ds}: no runs found under {RESULTS}/{ds}", ""]
            continue
        n_cls = next(iter(runs.values()))[1].shape[1]
        prior_train = train_prior(args.data_root, ds, n_cls)
        ds_rows = [run_metrics(ds, m, s, tag, *r, prior_train) for (m, tag, s), r in runs.items()]
        rows += ds_rows

        md += [f"## {ds}", "",
               "train prior: " + ("not found (pass --data-root)" if prior_train is None
                                  else ", ".join(f"{x:.3f}" for x in prior_train)), "",
               "| model | loss | n | AUC | AUPRC | AUPRC minority+ | BAcc argmax | BAcc tau(val prior) "
               "| BAcc tau(train prior) | ECE | QWK argmax | QWK tau |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for model in MODELS:
            for tag in ("asl", "ce"):
                rs = [r for r in ds_rows if r["model"] == model and r["loss"] == tag]
                if not rs:
                    continue
                g = lambda k: mean_sd([r.get(k, np.nan) for r in rs])  # noqa: E731
                md.append(f"| {model} | {tag} | {len(rs)} | {g('auc')} | {g('auprc')} | {g('auprc_minority')} "
                          f"| {g('bacc_argmax')} | {g('bacc_tau_val_prior')} | {g('bacc_tau_train_prior')} "
                          f"| {g('ece')} | {g('qwk_argmax')} | {g('qwk_tau')} |")
        md.append("")

        # paired bootstrap, conv_lattice - conv_base, published (ASL) runs
        seeds = [s for s in SEEDS if ("conv_lattice", "asl", s) in runs and ("conv_base", "asl", s) in runs]
        if seeds:
            yt = runs[("conv_base", "asl", seeds[0])][0]
            assert all((runs[(m, "asl", s)][0] == yt).all() for s in seeds for m in ("conv_base", "conv_lattice"))
            ci = paired_bootstrap(yt, [runs[("conv_lattice", "asl", s)][1] for s in seeds],
                                  [runs[("conv_base", "asl", s)][1] for s in seeds], args.boot, rng)
            md += [f"paired bootstrap ({args.boot} stratified resamples of the test split, mean over "
                   f"{len(seeds)} seeds), conv_lattice - conv_base: "
                   f"AUC [{ci['auc'][0]:+.4f}, {ci['auc'][1]:+.4f}], AUPRC [{ci['auprc'][0]:+.4f}, {ci['auprc'][1]:+.4f}]", ""]

        # reliability bins, pooled over seeds
        with open(os.path.join(AN, f"reliability_{ds}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "bin", "count", "confidence", "accuracy"])
            for model in ("conv_base", "conv_lattice"):
                ys = [runs[(model, "asl", s)] for s in SEEDS if (model, "asl", s) in runs]
                if ys:
                    _, bins = ece(np.concatenate([r[0] for r in ys]), np.concatenate([r[1] for r in ys]))
                    for b, n, c, a in bins:
                        w.writerow([model, int(b), int(n), f"{c:.4f}", f"{a:.4f}"])

        # cross-entropy control, paired on seed
        for label, (ma, ta), (mb, tb) in (
                ("conv_lattice: ASL - CE", ("conv_lattice", "asl"), ("conv_lattice", "ce")),
                ("conv_base: ASL - CE", ("conv_base", "asl"), ("conv_base", "ce")),
                ("CE: conv_lattice - conv_base", ("conv_lattice", "ce"), ("conv_base", "ce"))):
            pairs = [s for s in SEEDS if (ma, ta, s) in runs and (mb, tb, s) in runs]
            if not pairs:
                continue
            get = {(r["model"], r["loss"], r["seed"]): r for r in ds_rows}
            parts = []
            for k in ("auc", "auprc", "bacc_tau_val_prior"):
                d = [get[(ma, ta, s)][k] - get[(mb, tb, s)][k] for s in pairs]
                parts.append(f"{k} {np.mean(d):+.4f} ({sum(x > 0 for x in d)}/{len(d)} positive)")
            md += [f"CE control, {label}, seeds {pairs}: " + "; ".join(parts), ""]

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(AN, "revision_runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(AN, "revision_stats.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"wrote {AN}/revision_runs.csv, revision_stats.md, reliability_<ds>.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
