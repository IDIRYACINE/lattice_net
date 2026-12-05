#!/usr/bin/env python3
"""Statistics for the ConvLatticeNet revision controls (./conv_lattice.sh revision).

    <venv>/bin/python src/inspect/lattice_controls_stats.py [--boot 1000]

Reads the per-sample dumps patch/<ds>/<exp>_{test,val}/confusion_matrix.csv and writes
<paper>/analysis/controls_stats.md and controls_runs.csv. Every section is skipped, with a note,
when its runs are not there yet, so the script can be run on a partial queue.

  1. DermaMNIST-C: every model on the lesion-grouped split beside the official split, and the
     paired conv_lattice - conv_base difference on both.
  2. Capacity and dilation: conv_lattice against conv_base_wide (same parameter count, no stage)
     and against conv_lattice_k7_d1 / _k7_d2 (same stage and count, dilation 1 and 2).
  3. Learning curves: test AUC at 10 / 25 / 50 / 100% of one dataset's training split.
  4. Learning-rate search: the rate is chosen per model and dataset on the mean VALIDATION AUC
     over seeds; the test AUC is then read at that rate and at the paper's 1e-3.
  5. Uncertainty of conv_lattice - conv_base, split by source:
       seeds     t interval over the paired seed differences, test split fixed;
       test set  bootstrap of the test images (stratified by class), seeds fixed;
       both      each bootstrap replicate also redraws the seeds with replacement.
     The comparisons with the three published baselines in the main tables get seed intervals.
  6. Rarest class of every dataset: one-vs-rest AP and AUC, recall at the argmax and at tuned tau.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from scipy import stats as sps
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lattice_revision_stats as rs  # noqa: E402
import lattice_common as lc  # noqa: E402  (metric definitions shared with the paper tables)

ts = rs.ts
SEEDS = rs.SEEDS
PAPER_DS = rs.DATASETS
ALL_DS = PAPER_DS + ("derma_c",)
BASELINES = ("shufflenet_v2_x05", "squeezenet1_1", "mobilenetv3_small")
CTRL = ("conv_base_wide", "conv_lattice_k7_d1", "conv_lattice_k7_d2")
CORE = ("conv_base", "conv_lattice")
FRACTIONS = (10, 25, 50, 100)
LRS = ("0.0001", "0.0003", "0.001", "0.003", "0.01")
PAPER_LR = "0.001"
LR_DS = ("breast", "retina")
CURVE_DS = ("derma_c", "organs")

_cache: dict = {}


def load(ds, exp):
    if (ds, exp) not in _cache:
        _cache[(ds, exp)] = rs.load(ds, exp)
    return _cache[(ds, exp)]


def exp_name(ds, model, seed, frac=100, lr=PAPER_LR):
    if frac != 100:
        return f"{ds}_{model}_f{frac:02d}_s{seed}"
    if lr != PAPER_LR:
        return f"{ds}_{model}_lr{lr.replace('.', 'p')}_s{seed}"
    return f"{ds}_{model}_s{seed}"


def metrics(ds, run):
    """AUC, AUPRC (minority positive on binary tasks) and balanced accuracy at the tau tuned with
    the training prior on test, AUC on validation: the definitions of the paper tables."""
    yt, pt, yv, pv = run
    n = pt.shape[1]
    auc, apr = lc.auc_auprc(yt, pt, n)
    _, pred = lc.tuned(ds, yt, pt, yv, pv)
    bacc = 100 * ts._bacc(yt, pred, n)[0]
    return dict(auc=auc, auprc=apr, bacc=bacc, val_auc=ts._auc_ap(yv, pv, n)[0])


def collect(ds, model, frac=100, lr=PAPER_LR):
    """seed -> metrics for every finished run of this cell."""
    out = {}
    for seed in SEEDS:
        run = load(ds, exp_name(ds, model, seed, frac, lr))
        if run is not None:
            out[seed] = metrics(ds, run)
    return out


def ms(v, digits=3):
    v = np.asarray(list(v), dtype=float)
    if not len(v):
        return "n/a"
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.{digits}f}±{sd:.{digits}f}"


def t_interval(d):
    """Mean and 95% t interval of the paired seed differences."""
    d = np.asarray(d, dtype=float)
    if len(d) < 2:
        return float(d.mean()), float("nan"), float("nan")
    h = sps.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def paired(a, b, key="auc"):
    """Paired difference a - b over the common seeds: text for a table cell."""
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return "n/a"
    d = [a[s][key] - b[s][key] for s in seeds]
    m, lo, hi = t_interval(d)
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}] ({sum(x > 0 for x in d)}/{len(d)})"


def split_uncertainty(ds, n_boot, rng):
    """conv_lattice - conv_base on one dataset: the three intervals of section 5."""
    seeds = [s for s in SEEDS if all(load(ds, exp_name(ds, m, s)) is not None for m in CORE)]
    if len(seeds) < 2:
        return None
    yt = load(ds, exp_name(ds, "conv_base", seeds[0]))[0]
    pa = [load(ds, exp_name(ds, "conv_lattice", s))[1] for s in seeds]
    pb = [load(ds, exp_name(ds, "conv_base", s))[1] for s in seeds]
    n = pa[0].shape[1]
    by_class = [np.flatnonzero(yt == c) for c in range(n)]
    out = {}
    point = np.array([[lc.auc_auprc(yt, a, n)[k] - lc.auc_auprc(yt, b, n)[k] for a, b in zip(pa, pb)]
                      for k in (0, 1)])                                   # [metric, seed]
    boot = np.empty((n_boot, 2, len(seeds)))
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by_class if len(ix)])
        y = yt[idx]
        for j, (a, b) in enumerate(zip(pa, pb)):
            ra, rb = lc.auc_auprc(y, a[idx], n), lc.auc_auprc(y, b[idx], n)
            boot[i, 0, j], boot[i, 1, j] = ra[0] - rb[0], ra[1] - rb[1]
    for k, name in enumerate(("auc", "auprc")):
        mean, lo, hi = t_interval(point[k])
        test_only = boot[:, k, :].mean(axis=1)
        pick = rng.integers(0, len(seeds), size=(n_boot, len(seeds)))
        both = np.take_along_axis(boot[:, k, :], pick, axis=1).mean(axis=1)
        out[name] = dict(n=len(seeds), mean=mean, seeds=(lo, hi),
                         test=tuple(np.percentile(test_only, [2.5, 97.5])),
                         both=tuple(np.percentile(both, [2.5, 97.5])))
    return out


def rarest_class(ds):
    """Rarest test class: one-vs-rest AP/AUC and recall, conv_base against conv_lattice."""
    rows = {m: [] for m in CORE}
    info = None
    for seed in SEEDS:
        runs = {m: load(ds, exp_name(ds, m, seed)) for m in CORE}
        if any(r is None for r in runs.values()):
            continue
        for m, (yt, pt, yv, pv) in runs.items():
            n = pt.shape[1]
            counts = np.bincount(yt, minlength=n)
            c = int(np.argmin(np.where(counts > 0, counts, counts.max() + 1)))
            info = (c, int(counts[c]), len(yt))
            _, pred = lc.tuned(ds, yt, pt, yv, pv)
            rows[m].append(dict(
                ap=average_precision_score(yt == c, pt[:, c]),
                auc=roc_auc_score(yt == c, pt[:, c]),
                rec_argmax=float((pt.argmax(1)[yt == c] == c).mean()),
                rec_tau=float((pred[yt == c] == c).mean())))
    return info, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    md = ["# Revision controls (ConvLatticeNet)", "",
          "Paired differences are `mean [95% t interval over seeds] (seeds positive / seeds)`.", ""]
    csv_rows = []

    def keep(ds, model, cell, frac=100, lr=PAPER_LR):
        for seed, m in cell.items():
            csv_rows.append(dict(dataset=ds, model=model, seed=seed, fraction=frac, lr=lr, **m))

    # ---- 1. DermaMNIST-C ---------------------------------------------------------------------
    md += ["## 1. DermaMNIST-C (lesion-grouped split) beside the official split", "",
           "| model | split | n | AUC | AUPRC | BAcc at tau |", "|---|---|---|---|---|---|"]
    cells = {}
    for model in CORE + CTRL + BASELINES:
        for ds in ("derma", "derma_c"):
            cells[(ds, model)] = c = collect(ds, model)
            keep(ds, model, c)
            if c:
                md.append(f"| {model} | {ds} | {len(c)} | {ms(x['auc'] for x in c.values())} "
                          f"| {ms(x['auprc'] for x in c.values())} | {ms((x['bacc'] for x in c.values()), 1)} |")
    md.append("")
    for ds in ("derma", "derma_c"):
        a, b = cells[(ds, "conv_lattice")], cells[(ds, "conv_base")]
        md.append(f"conv_lattice - conv_base on {ds}: AUC {paired(a, b)}; AUPRC {paired(a, b, 'auprc')}; "
                  f"BAcc {paired(a, b, 'bacc')}")
    md.append("")

    # ---- 2. capacity and dilation --------------------------------------------------------------
    md += ["## 2. Capacity and dilation controls (test AUC)", "",
           "conv_base_wide has conv_lattice's parameter count and no stage; k7_d1 and k7_d2 are the "
           "same stage with the same count at dilation 1 and 2 (conv_lattice is dilation 4).", "",
           "| dataset | conv_base | conv_base_wide | k7_d1 | k7_d2 | conv_lattice (d4) "
           "| lattice - wide | lattice - d1 | lattice - d2 |", "|---|---|---|---|---|---|---|---|---|"]
    for ds in ALL_DS:
        c = {m: collect(ds, m) for m in CORE + CTRL}
        for m in CTRL:
            if ds not in ("derma", "derma_c"):          # those two are already kept by section 1
                keep(ds, m, c[m])
        if not any(c[m] for m in CTRL):
            continue
        cell = lambda m: ms(x["auc"] for x in c[m].values())  # noqa: E731
        md.append(f"| {ds} | {cell('conv_base')} | {cell('conv_base_wide')} | {cell('conv_lattice_k7_d1')} "
                  f"| {cell('conv_lattice_k7_d2')} | {cell('conv_lattice')} "
                  f"| {paired(c['conv_lattice'], c['conv_base_wide'])} "
                  f"| {paired(c['conv_lattice'], c['conv_lattice_k7_d1'])} "
                  f"| {paired(c['conv_lattice'], c['conv_lattice_k7_d2'])} |")
    md.append("")

    # ---- 3. learning curves --------------------------------------------------------------------
    md += ["## 3. Learning curves (test AUC by share of the training split)", ""]
    for ds in CURVE_DS:
        c = {(m, f): collect(ds, m, frac=f) for m in CORE + BASELINES for f in FRACTIONS}
        if not any(c[(m, f)] for m in CORE for f in FRACTIONS if f != 100):
            md += [f"{ds}: no fraction runs yet", ""]
            continue
        md += [f"### {ds}", "", "| model | " + " | ".join(f"{f}%" for f in FRACTIONS) + " |",
               "|---|" + "---|" * len(FRACTIONS)]
        for m in CORE + BASELINES:
            for f in FRACTIONS:
                if f != 100:
                    keep(ds, m, c[(m, f)], frac=f)
            md.append(f"| {m} | " + " | ".join(ms(x["auc"] for x in c[(m, f)].values()) for f in FRACTIONS) + " |")
        md.append("| conv_lattice - conv_base | "
                  + " | ".join(paired(c[("conv_lattice", f)], c[("conv_base", f)]) for f in FRACTIONS) + " |")
        for b in BASELINES:
            md.append(f"| conv_base - {b} | "
                      + " | ".join(paired(c[("conv_base", f)], c[(b, f)]) for f in FRACTIONS) + " |")
        md.append("")

    # ---- 4. learning-rate search ---------------------------------------------------------------
    md += ["## 4. Learning-rate search (rate chosen on mean validation AUC)", ""]
    for ds in LR_DS:
        c = {(m, lr): collect(ds, m, lr=lr) for m in CORE + BASELINES for lr in LRS}
        if not any(c[(m, lr)] for m in CORE + BASELINES for lr in LRS if lr != PAPER_LR):
            md += [f"{ds}: no learning-rate runs yet", ""]
            continue
        md += [f"### {ds}", "", "validation AUC / test AUC, mean over seeds", "",
               "| model | " + " | ".join(LRS) + " | chosen | test at chosen | test at 1e-3 |",
               "|---|" + "---|" * (len(LRS) + 3)]
        chosen = {}
        for m in CORE + BASELINES:
            val = {lr: np.mean([x["val_auc"] for x in c[(m, lr)].values()]) for lr in LRS if c[(m, lr)]}
            for lr in LRS:
                if lr != PAPER_LR:
                    keep(ds, m, c[(m, lr)], lr=lr)
            if not val:
                continue
            best = max(val, key=val.get)
            chosen[m] = c[(m, best)]
            cells = [f"{val[lr]:.3f} / {np.mean([x['auc'] for x in c[(m, lr)].values()]):.3f} (n={len(c[(m, lr)])})"
                     if lr in val else "n/a" for lr in LRS]
            md.append(f"| {m} | " + " | ".join(cells) + f" | {best} | {ms(x['auc'] for x in chosen[m].values())} "
                      f"| {ms(x['auc'] for x in c[(m, PAPER_LR)].values())} |")
        md.append("")
        if "conv_base" in chosen:
            for b in BASELINES:
                if b in chosen:
                    md.append(f"each at its chosen rate, conv_base - {b}: AUC {paired(chosen['conv_base'], chosen[b])}")
            if "conv_lattice" in chosen:
                md.append("each at its chosen rate, conv_lattice - conv_base: AUC "
                          f"{paired(chosen['conv_lattice'], chosen['conv_base'])}")
            md.append("")

    # ---- 5. uncertainty by source --------------------------------------------------------------
    md += ["## 5. conv_lattice - conv_base: 95% intervals by source of uncertainty", "",
           f"seeds: t interval, test split fixed. test set: {args.boot} stratified resamples of the test "
           "images, seeds fixed. both: each resample also redraws the seeds.", "",
           "| dataset | metric | n seeds | mean | seeds only | test set only | both |", "|---|---|---|---|---|---|---|"]
    for ds in ALL_DS:
        u = split_uncertainty(ds, args.boot, rng)
        if u is None:
            continue
        for k in ("auc", "auprc"):
            r = u[k]
            md.append(f"| {ds} | {k} | {r['n']} | {r['mean']:+.4f} | [{r['seeds'][0]:+.4f}, {r['seeds'][1]:+.4f}] "
                      f"| [{r['test'][0]:+.4f}, {r['test'][1]:+.4f}] | [{r['both'][0]:+.4f}, {r['both'][1]:+.4f}] |")
    md.append("")

    # ---- 5b. the other main comparisons, seed intervals ----------------------------------------
    md += ["## 5b. Main-table comparisons with the published baselines (test AUC, seed intervals)", "",
           "| dataset | " + " | ".join(f"{m} - {b}" for m in CORE for b in BASELINES) + " |",
           "|---|" + "---|" * (len(CORE) * len(BASELINES))]
    for ds in ALL_DS:
        c = {m: collect(ds, m) for m in CORE + BASELINES}
        if not all(c[m] for m in CORE) or not any(c[b] for b in BASELINES):
            continue
        md.append(f"| {ds} | " + " | ".join(paired(c[m], c[b]) for m in CORE for b in BASELINES) + " |")
    md.append("")

    # ---- 6. rarest class -----------------------------------------------------------------------
    md += ["## 6. Rarest test class, one-vs-rest", "",
           "| dataset | class index (test images) | model | AP | AUC | recall argmax | recall at tau |",
           "|---|---|---|---|---|---|---|"]
    for ds in ALL_DS:
        info, rows = rarest_class(ds)
        if info is None:
            continue
        for m in CORE:
            g = lambda k: ms(r[k] for r in rows[m])  # noqa: E731
            md.append(f"| {ds} | {info[0]} ({info[1]} of {info[2]}) | {m} | {g('ap')} | {g('auc')} "
                      f"| {g('rec_argmax')} | {g('rec_tau')} |")
        d = {k: np.mean([a[k] - b[k] for a, b in zip(rows["conv_lattice"], rows["conv_base"])])
             for k in ("ap", "auc", "rec_argmax", "rec_tau")}
        md.append(f"| {ds} | | lattice - base | {d['ap']:+.3f} | {d['auc']:+.3f} | {d['rec_argmax']:+.3f} "
                  f"| {d['rec_tau']:+.3f} |")
    md.append("")

    os.makedirs(rs.AN, exist_ok=True)
    keys = ["dataset", "model", "seed", "fraction", "lr", "auc", "auprc", "bacc", "val_auc"]
    with open(os.path.join(rs.AN, "controls_runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in csv_rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(rs.AN, "controls_stats.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"wrote {rs.AN}/controls_stats.md and controls_runs.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
