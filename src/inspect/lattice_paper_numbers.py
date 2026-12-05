#!/usr/bin/env python3
"""Every result number quoted in the prose of the ConvLatticeNet paper, and the tables built
for the revision, computed from the per-sample dumps under patch/.

    DATA_ROOT=<dir with the *_224 class folders> <venv>/bin/python src/inspect/lattice_paper_numbers.py [--boot 2000]

Run after src/inspect/make_lattice_tables.py (whose analysis/all_runs.csv and tests.csv it reads
and cross-checks) and src/inspect/lattice_mixed_effects.py (analysis/mixed_effects.csv). The
metric definitions are those of src/inspect/lattice_common.py, shared with every other script.

Writes, under <paper>/:
  tables/numbers_results.tex      \\N{...} macros: every per-dataset, paired, pooled, control,
                                   calibration and rarest-class number used in the text
  tables/main_results.tex         Table: the two proposed models and the three baselines on the
                                   six datasets, all metrics, with the paired difference and its
                                   95% seed interval
  tables/controls_stage.tex       Table: capacity, dilation and kernel-geometry controls (AUC)
  tables/controls_data.tex        Table: learning curves and learning-rate search
  tables/controls_paired.tex      Table: ConvLatticeNet - ConvBase by source of uncertainty, with
                                   the rarest class of every dataset
  tables/ce_control.tex           Table (supplement): the cross-entropy control
  assets/fig_class_distribution.tex  Figure (supplement): class counts of every split
  analysis/paper_numbers.csv      every run's metrics as computed here

Key scheme of the macros (model keys in MK below; metric keys auc, auprc, bbrier, ece (3
decimals), bacc0, bacct (balanced accuracy in points at the argmax / tuned tau, 1 decimal)):
  <ds>.<m>.<k>          seed mean          <ds>.<m>.<k>.sd   <ds>.<m>.<k>.pm   mean+-sd
  <ds>.<a>-<b>.<k>      mean paired difference (signed); .k4 four decimals; .pos seeds positive;
                        .n seeds; .ci 95% t interval over seeds; .min / .max paired extremes
  test.<a>-<b>.<k>.<f>  pooled Wilcoxon (f in d, d4, agree, n, p, ph, r, tost)
  re.<a>-<b>.<k>.<f>    random-effects estimate (f in mu, ci, p, ph)
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lattice_common as lc  # noqa: E402
from lattice_revision_stats import ece as ece_fn  # noqa: E402

ts = lc.ts
SEEDS = lc.SEEDS
DS6 = ("derma", "breast", "pneumonia", "organs", "retina", "blood")
DSN = {"derma": "DermaMNIST", "breast": "BreastMNIST", "pneumonia": "PneumoniaMNIST", "organs": "OrganSMNIST",
       "retina": "RetinaMNIST", "blood": "BloodMNIST", "derma_c": "DermaMNIST-C"}
# model code name -> macro key
MK = {"conv_base": "base", "conv_lattice": "lat", "latelocal": "latelocal", "latefold_ds": "latefoldds",
      "latefold_cs": "latefoldcs", "latefold_dp": "latefolddp", "latefold_c": "latefoldc", "latefold_d": "latefoldd",
      "conv_lattice_pre": "latpre", "conv_lattice2": "lattwo", "latelocal_bn": "latelocalbn",
      "conv_base_ln": "baseln", "conv_lattice_ln": "latln",
      "conv_base_wide": "wide", "conv_lattice_k7_d1": "dI", "conv_lattice_k7_d2": "dII",
      "conv_lattice_k3_d4": "kIII", "conv_lattice_k5_d4": "kV", "conv_lattice_56": "pos56",
      "shufflenet_v2_x05": "shuf", "squeezenet1_1": "sqz", "mobilenetv3_small": "mnv"}
LADDER = ("conv_base", "latelocal", "latefold_ds", "latefold_cs", "latefold_dp", "latefold_c", "latefold_d",
          "conv_lattice", "conv_lattice_pre", "conv_lattice2", "latelocal_bn", "conv_base_ln", "conv_lattice_ln")
BASELINES = ("shufflenet_v2_x05", "squeezenet1_1", "mobilenetv3_small")
BDISP = {"shufflenet_v2_x05": "ShuffleNetV2 $\\times0.5$", "squeezenet1_1": "SqueezeNet 1.1",
         "mobilenetv3_small": "MobileNetV3-Small"}
CTRL = ("conv_base_wide", "conv_lattice_k7_d1", "conv_lattice_k7_d2")
GEO = ("conv_lattice_k3_d4", "conv_lattice_k5_d4", "conv_lattice_56")
CORE = ("conv_base", "conv_lattice")
FRACS = (10, 25, 50)
CURVE_DS = ("derma_c", "organs")
LR_DS = ("breast", "retina")
LRS = ("0.0001", "0.0003", "0.001", "0.003", "0.01")
LR_TEX = {"0.0001": "10^{-4}", "0.0003": "3\\times10^{-4}", "0.001": "10^{-3}", "0.003": "3\\times10^{-3}",
          "0.01": "10^{-2}"}
CE_SEEDS = (42, 123, 456)
METRICS3 = ("auc", "auprc", "bbrier", "ece")
METRICS1 = ("bacc0", "bacct")
# class names in index order. derma_c: the paper's runs were made on the pre-2026-12-05 layout of
# tools/prepare_dermamnist_c.py (--legacy-order), where index 4 is melanoma and index 5 melanocytic
# nevi (verified against the dumps' label counts); lattice_common.tuned asserts the order matches.
CLASSES = {
    "derma": ["AKIEC", "BCC", "BKL", "DF", "NV", "MEL", "VASC"],
    "derma_c": ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"],
    "breast": ["malignant", "normal/benign"], "pneumonia": ["normal", "pneumonia"],
    "organs": ["bladder", "femur-L", "femur-R", "heart", "kidney-L", "kidney-R", "liver", "lung-L", "lung-R",
               "pancreas", "spleen"],
    "retina": ["grade 0", "grade 1", "grade 2", "grade 3", "grade 4"],
    "blood": ["Baso", "Eos", "Erb", "IG", "Lym", "Mono", "Neu", "Plt"],
}
RARE_NAME = {"derma": "dermatofibroma", "derma_c": "dermatofibroma", "breast": "malignant", "pneumonia": "normal",
             "organs": None, "retina": "grade 4", "blood": None}

N = lc.Numbers("src/inspect/lattice_paper_numbers.py")


# ------------------------------------------------------------------ run metrics ---

def exp_name(ds, model, seed, tag=""):
    return f"{ds}_{model}{tag}_s{seed}"


_RUN: dict = {}


def run(ds, model, seed, tag=""):
    """Metrics of one run (None if absent). tag: '', '_ce', '_f10', '_lr0p003', ..."""
    key = (ds, model, seed, tag)
    if key in _RUN:
        return _RUN[key]
    exp = exp_name(ds, model, seed, tag)
    r = lc.load(ds, exp)
    if r is None:
        _RUN[key] = None
        return None
    yt, pt, yv, pv = r
    n = pt.shape[1]
    tau, pred = lc.tuned(ds, yt, pt, yv, pv)
    auc, apr = lc.auc_auprc(yt, pt, n)
    out = dict(ds=ds, model=model, seed=seed, tag=tag, n=n, auc=auc, auprc=apr,
               bbrier=ts._balanced_brier(yt, pt, n), ece=ece_fn(yt, pt)[0],
               bacc0=100 * ts._bacc(yt, pt.argmax(1), n)[0], bacct=100 * ts._bacc(yt, pred, n)[0], tau=tau,
               acc=float((pt.argmax(1) == yt).mean()), val_auc=ts._auc_ap(yv, pv, n)[0],
               rec=[float((pred[yt == c] == c).mean()) for c in range(n)],
               cauc=[roc_auc_score(yt == c, pt[:, c]) if 0 < (yt == c).sum() < len(yt) else math.nan
                     for c in range(n)],
               cap=[average_precision_score(yt == c, pt[:, c]) for c in range(n)],
               rec0=[float((pt.argmax(1)[yt == c] == c).mean()) for c in range(n)])
    if ds == "retina":
        out["qwk0"] = cohen_kappa_score(yt, pt.argmax(1), weights="quadratic")
        out["qwkt"] = cohen_kappa_score(yt, pred, weights="quadratic")
    log = os.path.join(lc.RESULTS, ds, exp, "summary.csv")
    rows = list(csv.DictReader(open(log))) if os.path.exists(log) else []
    out["train_loss"] = float(rows[-1]["train_loss"]) if rows else math.nan
    out["best_ep"] = int(np.argmax([float(x["eval_auc_roc"]) for x in rows])) if rows else -1
    out["epochs"] = len(rows)
    out["_y"] = (yt, pt, yv, pv)
    _RUN[key] = out
    return out


def cell(ds, model, tag="", seeds=SEEDS):
    return {s: r for s in seeds if (r := run(ds, model, s, tag)) is not None}


def mean(v):
    v = [x for x in v if not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else math.nan


def sd(v):
    v = [x for x in v if not (isinstance(x, float) and math.isnan(x))]
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


DEC = {"auc": 3, "auprc": 3, "bbrier": 3, "ece": 3, "bacc0": 1, "bacct": 1, "qwk0": 3, "qwkt": 3, "val_auc": 3,
       "train_loss": 3, "acc": 3, "tau": 2}


def put_cell(ds, mkey, c):
    """Seed mean / sd / mean+-sd of every metric of one cell."""
    if not c:
        return
    for k in DEC:
        vals = [r[k] for r in c.values() if k in r]
        if not vals:
            continue
        d = DEC[k]
        N.put(f"{ds}.{mkey}.{k}", lc.fnum(mean(vals), d))
        N.put(f"{ds}.{mkey}.{k}.sd", lc.fnum(sd(vals), d))
        N.put(f"{ds}.{mkey}.{k}.pm", lc.fpm(mean(vals), sd(vals), d))
    N.put(f"{ds}.{mkey}.n", lc.fint(len(c)))
    eps = [r["best_ep"] for r in c.values()]
    N.put(f"{ds}.{mkey}.bestep.min", lc.fint(min(eps) + 1))
    N.put(f"{ds}.{mkey}.bestep.max", lc.fint(max(eps) + 1))


def paired_d(a, b, k):
    s = sorted(set(a) & set(b))
    return [a[x][k] - b[x][k] for x in s]


def put_pair(ds, akey, bkey, a, b, metrics=("auc", "auprc", "bbrier", "ece", "bacc0", "bacct")):
    if not a or not b:
        return
    for k in metrics:
        d = paired_d(a, b, k)
        if not d:
            continue
        dd = DEC[k]
        m, lo, hi = lc.t_interval(d) if len(d) > 1 else (d[0], math.nan, math.nan)
        p = f"{ds}.{akey}-{bkey}.{k}"
        N.put(p, lc.fsigned(m, dd))
        N.put(p + ".4", lc.fsigned(m, dd + 1))
        N.put(p + ".pos", lc.fint(sum(x > 0 for x in d)))
        N.put(p + ".neg", lc.fint(sum(x < 0 for x in d)))
        N.put(p + ".n", lc.fint(len(d)))
        N.put(p + ".min", lc.fsigned(min(d), dd))
        N.put(p + ".max", lc.fsigned(max(d), dd))
        if len(d) > 1:
            N.put(p + ".ci", lc.fci(lo, hi, dd))
            N.put(p + ".ci4", lc.fci(lo, hi, dd + 1))


def pm_tex(vals, d=3, bold=False):
    vals = list(vals)
    if not vals:
        return "--"
    s = f"{mean(vals):.{d}f}{{\\scriptsize$\\pm${sd(vals):.{d}f}}}"
    return f"\\textbf{{{s}}}" if bold else s


def signed_tex(v, d=3):
    r = round(v, d)
    return f"{0.0:.{d}f}" if r == 0 else f"{r:+.{d}f}".replace("-", "$-$")


def ci_tex(lo, hi, d=3):
    return f"[{signed_tex(lo, d)}, {signed_tex(hi, d)}]"


# ------------------------------------------------------------------- bootstrap ---

def uncertainty(ds, n_boot, rng):
    """conv_lattice - conv_base: 95% intervals from seeds, from test images, and from both."""
    seeds = [s for s in SEEDS if run(ds, "conv_base", s) and run(ds, "conv_lattice", s)]
    yt = run(ds, "conv_base", seeds[0])["_y"][0]
    pa = [run(ds, "conv_lattice", s)["_y"][1] for s in seeds]
    pb = [run(ds, "conv_base", s)["_y"][1] for s in seeds]
    n = pa[0].shape[1]
    for s in seeds:
        assert np.array_equal(run(ds, "conv_lattice", s)["_y"][0], yt)
    by_class = [np.flatnonzero(yt == c) for c in range(n)]
    point = np.array([[lc.auc_auprc(yt, a, n)[k] - lc.auc_auprc(yt, b, n)[k] for a, b in zip(pa, pb)]
                      for k in (0, 1)])
    boot = np.empty((n_boot, 2, len(seeds)))
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by_class if len(ix)])
        y = yt[idx]
        for j, (a, b) in enumerate(zip(pa, pb)):
            ra, rb = lc.auc_auprc(y, a[idx], n), lc.auc_auprc(y, b[idx], n)
            boot[i, 0, j], boot[i, 1, j] = ra[0] - rb[0], ra[1] - rb[1]
    out = {}
    for k, name in enumerate(("auc", "auprc")):
        m, lo, hi = lc.t_interval(point[k])
        test_only = boot[:, k, :].mean(axis=1)
        pick = rng.integers(0, len(seeds), size=(n_boot, len(seeds)))
        both = np.take_along_axis(boot[:, k, :], pick, axis=1).mean(axis=1)
        out[name] = dict(mean=m, seeds=(lo, hi), test=tuple(np.percentile(test_only, [2.5, 97.5])),
                         both=tuple(np.percentile(both, [2.5, 97.5])))
    return out


# ---------------------------------------------------------------------- tables ---

def _write(fname, lines):
    path = os.path.join(lc.TAB, fname)
    with open(path, "w") as fh:
        fh.write("% GENERATED by src/inspect/lattice_paper_numbers.py -- do not edit.\n" + "\n".join(lines) + "\n")


def main_results_table(cells, unc):
    """Two datasets side by side per block; rows: the five models and the paired difference."""
    cols = (("auc", "AUC", 3), ("auprc", "AUPRC", 3), ("bacct", "BAcc", 1), ("bbrier", "BBS$\\downarrow$", 3),
            ("ece", "ECE$\\downarrow$", 3))
    L = ["\\begin{table*}[t]", "\\centering",
         "\\caption{Test results of the two proposed models and the three lightweight baselines, all trained from "
         "scratch under one protocol (mean$\\pm$std over five seeds). AUPRC is macro on multi-class tasks and "
         "minority-positive on the binary ones; BAcc is balanced accuracy (points) at the operating point tuned on "
         "validation; BBS is the balanced Brier score; ECE the expected calibration error ($15$ bins). The last two "
         "rows of each block give the paired difference \\model{} $-$ \\base{} over the five matched seeds with the "
         "number of seeds on which it is positive, and its $95\\%$ $t$ interval over seeds. Bold: best of the five "
         "models (lowest for BBS and ECE).}",
         "\\label{tab:main_results}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\renewcommand{\\arraystretch}{1.12}", "\\begin{adjustbox}{max width=\\linewidth}",
         "\\begin{tabular}{@{}l" + "c" * 5 + "@{\\hspace{8pt}}" + "c" * 5 + "@{}}", "\\toprule"]
    models = (("conv_base", "\\base{}"), ("conv_lattice", "\\model{}")) + tuple((b, BDISP[b]) for b in BASELINES)
    for left, right in (("derma", "breast"), ("pneumonia", "organs"), ("retina", "blood")):
        L.append(f" & \\multicolumn{{5}}{{c}}{{\\textbf{{{DSN[left]}}}}} & \\multicolumn{{5}}{{c}}{{\\textbf{{{DSN[right]}}}}} \\\\")
        L.append("\\cmidrule(lr){2-6}\\cmidrule(l){7-11}")
        L.append("\\textbf{Model} & " + " & ".join(f"\\textbf{{{c[1]}}}" for c in cols) + " & "
                 + " & ".join(f"\\textbf{{{c[1]}}}" for c in cols) + " \\\\")
        L.append("\\midrule")
        best = {}
        for ds in (left, right):
            for k, _, d in cols:
                vals = {m: round(mean(r[k] for r in cells[(ds, m)].values()), d) for m, _ in models}
                best[(ds, k)] = (min if k in ("bbrier", "ece") else max)(vals.values())
        for m, disp in models:
            row = [disp]
            for ds in (left, right):
                for k, _, d in cols:
                    v = [r[k] for r in cells[(ds, m)].values()]
                    row.append(pm_tex(v, d, bold=round(mean(v), d) == best[(ds, k)]))
            L.append(" & ".join(row) + " \\\\")
        L.append("\\cmidrule(lr){2-6}\\cmidrule(l){7-11}")
        drow, crow = ["$\\Delta$ (seeds $>0$)"], ["\\quad $95\\%$ CI"]
        for ds in (left, right):
            a, b = cells[(ds, "conv_lattice")], cells[(ds, "conv_base")]
            for k, _, d in cols:
                dd = paired_d(a, b, k)
                m, lo, hi = lc.t_interval(dd)
                drow.append(f"{signed_tex(m, d)} ({sum(x > 0 for x in dd)}/{len(dd)})")
                crow.append(f"{{\\scriptsize {ci_tex(lo, hi, d)}}}")
        L += [" & ".join(drow) + " \\\\", " & ".join(crow) + " \\\\"]
        L.append("\\midrule" if right != "blood" else "\\bottomrule")
    L += ["\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]
    _write("main_results.tex", L)


def controls_stage_table(cells):
    models = ("conv_base", "conv_base_wide", "conv_lattice_k7_d1", "conv_lattice_k7_d2", "conv_lattice_k3_d4",
              "conv_lattice_k5_d4", "conv_lattice_56", "conv_lattice")
    head = ("\\base{}", "wide", "$7{\\times}7$/1", "$7{\\times}7$/2", "$3{\\times}3$/4", "$5{\\times}5$/4",
            "at $56^2$", "\\model{}")
    L = ["\\begin{table*}[t]", "\\centering",
         "\\caption{Controls on the lattice stage: test AUC (mean$\\pm$std over five seeds). \\emph{wide}: \\base{} "
         "widened to the parameter count of \\model{}, no stage. $k{\\times}k/d$: the stage of \\model{} with a "
         "$k\\times k$ depthwise kernel at dilation $d$ (\\model{} is $7{\\times}7/4$). \\emph{at $56^2$}: the stage "
         "placed at $56\\times56$, before the last pooling. The last two columns give the paired difference of \\model{} "
         "against \\emph{wide} and against the dilation-$1$ stage, with seeds positive. Kernel width and placement were "
         "run on the six official splits only.}",
         "\\label{tab:controls_stage}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\renewcommand{\\arraystretch}{1.12}", "\\begin{adjustbox}{max width=\\linewidth}",
         "\\begin{tabular}{@{}l" + "c" * len(models) + "cc@{}}", "\\toprule",
         " & & \\multicolumn{1}{c}{\\textbf{Capacity}} & \\multicolumn{2}{c}{\\textbf{Dilation at $7{\\times}7$}} & "
         "\\multicolumn{2}{c}{\\textbf{Width at dilation 4}} & \\textbf{Placement} & & "
         "\\multicolumn{2}{c}{$\\boldsymbol{\\Delta}$ \\textbf{\\model{} vs}} \\\\",
         "\\cmidrule(lr){3-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}\\cmidrule(l){10-11}",
         "\\textbf{Dataset} & " + " & ".join(f"\\textbf{{{h}}}" for h in head) + " & \\textbf{wide} & \\textbf{$7{\\times}7$/1} \\\\",
         "\\midrule"]
    for ds in DS6 + ("derma_c",):
        row = [DSN[ds]]
        for m in models:
            v = [r["auc"] for r in cells.get((ds, m), {}).values()]
            row.append(pm_tex(v) if v else "--")
        lat = cells[(ds, "conv_lattice")]
        for other in ("conv_base_wide", "conv_lattice_k7_d1"):
            d = paired_d(lat, cells[(ds, other)], "auc")
            row.append(f"{signed_tex(mean(d))} ({sum(x > 0 for x in d)}/{len(d)})")
        if ds == "derma_c":
            L.append("\\midrule")
        L.append(" & ".join(row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]
    _write("controls_stage.tex", L)


def controls_data_table(curves, lrc, chosen):
    models = CORE + BASELINES
    disp = {"conv_base": "\\base{}", "conv_lattice": "\\model{}", **BDISP}
    L = ["\\begin{table*}[t]", "\\centering",
         "\\caption{Data-size and tuning controls (test AUC, mean$\\pm$std). (a) Learning curves: a class-stratified, "
         "nested share of the training split, validation and test splits unchanged, three seeds ($100\\%$: the full "
         "runs, five seeds). (b) Learning-rate search on the two smallest datasets, five seeds per rate: the rate "
         "chosen on mean validation AUC among $10^{-4}$, $3\\times10^{-4}$, $10^{-3}$, $3\\times10^{-3}$ and "
         "$10^{-2}$, the test AUC at that rate, and the test AUC at the shared rate $10^{-3}$ of the main tables.}",
         "\\label{tab:controls_data}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\renewcommand{\\arraystretch}{1.12}",
         "\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular}{@{}l" + "c" * 8 + "@{}}", "\\toprule",
         "\\multicolumn{9}{@{}l}{\\emph{(a) Learning curves}} \\\\",
         " & \\multicolumn{4}{c}{\\textbf{DermaMNIST-C}} & \\multicolumn{4}{c}{\\textbf{OrganSMNIST}} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
         "\\textbf{Model} & " + " & ".join(f"\\textbf{{{f}\\%}}" for f in (10, 25, 50, 100)) * 1 + " & "
         + " & ".join(f"\\textbf{{{f}\\%}}" for f in (10, 25, 50, 100)) + " \\\\", "\\midrule"]
    for m in models:
        row = [disp[m]]
        for ds in CURVE_DS:
            for f in FRACS + (100,):
                v = [r["auc"] for r in curves[(ds, m, f)].values()]
                row.append(pm_tex(v) if v else "--")
        L.append(" & ".join(row) + " \\\\")
    row = ["$\\Delta$ \\model{} $-$ \\base{}"]
    for ds in CURVE_DS:
        for f in FRACS + (100,):
            d = paired_d(curves[(ds, "conv_lattice", f)], curves[(ds, "conv_base", f)], "auc")
            row.append(f"{signed_tex(mean(d))} ({sum(x > 0 for x in d)}/{len(d)})")
    L += ["\\midrule", " & ".join(row) + " \\\\", "\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "",
          "\\medskip", "\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular}{@{}l" + "c" * 6 + "@{}}",
          "\\toprule", "\\multicolumn{7}{@{}l}{\\emph{(b) Learning-rate search}} \\\\",
          " & \\multicolumn{3}{c}{\\textbf{BreastMNIST}} & \\multicolumn{3}{c}{\\textbf{RetinaMNIST}} \\\\",
          "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
          "\\textbf{Model} & \\textbf{chosen rate} & \\textbf{AUC at chosen} & \\textbf{AUC at $10^{-3}$} & "
          "\\textbf{chosen rate} & \\textbf{AUC at chosen} & \\textbf{AUC at $10^{-3}$} \\\\", "\\midrule"]
    for m in models:
        row = [disp[m]]
        for ds in LR_DS:
            lr = chosen[(ds, m)]
            row += [f"${LR_TEX[lr]}$", pm_tex(r["auc"] for r in lrc[(ds, m, lr)].values()),
                    pm_tex(r["auc"] for r in lrc[(ds, m, "0.001")].values())]
        L.append(" & ".join(row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]
    _write("controls_data.tex", L)


def controls_paired_table(unc, rare):
    L = ["\\begin{table*}[t]", "\\centering",
         "\\caption{\\model{} $-$ \\base{}: paired difference in AUC and AUPRC with three $95\\%$ intervals, from the "
         "five seeds with the test split fixed ($t$ interval), from the test images with the seeds fixed ($B$ "
         "class-stratified resamples), and from both (each resample also redraws the seeds); and the rarest test "
         "class of each dataset, one-vs-rest average precision (AP) and recall at the tuned operating point, "
         "\\base{} $\\to$ \\model{} (seed means).}",
         "\\label{tab:controls_paired}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\renewcommand{\\arraystretch}{1.12}", "\\begin{adjustbox}{max width=\\linewidth}",
         "\\begin{tabular}{@{}l rccc rcc l cc@{}}", "\\toprule",
         " & \\multicolumn{4}{c}{$\\boldsymbol{\\Delta}$\\textbf{AUC}} & \\multicolumn{3}{c}{$\\boldsymbol{\\Delta}$\\textbf{AUPRC}} & "
         "\\multicolumn{3}{c}{\\textbf{Rarest test class}} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}",
         "\\textbf{Dataset} & \\textbf{mean} & \\textbf{seeds} & \\textbf{test set} & \\textbf{both} & \\textbf{mean} & "
         "\\textbf{seeds} & \\textbf{both} & \\textbf{class ($n$)} & \\textbf{AP} & \\textbf{recall} \\\\", "\\midrule"]
    for ds in DS6 + ("derma_c",):
        u = unc[ds]
        a, c = u["auc"], u["auprc"]
        info, rows = rare[ds]
        cname = CLASSES[ds][info[0]]
        ap = f"{mean(r['ap'] for r in rows['conv_base']):.3f} $\\to$ {mean(r['ap'] for r in rows['conv_lattice']):.3f}"
        rc = f"{mean(r['rec_tau'] for r in rows['conv_base']):.2f} $\\to$ {mean(r['rec_tau'] for r in rows['conv_lattice']):.2f}"
        if ds == "derma_c":
            L.append("\\midrule")
        L.append(f"{DSN[ds]} & {signed_tex(a['mean'])} & {ci_tex(*a['seeds'])} & {ci_tex(*a['test'])} & "
                 f"{ci_tex(*a['both'])} & {signed_tex(c['mean'])} & {ci_tex(*c['seeds'])} & {ci_tex(*c['both'])} & "
                 f"{cname} ({info[1]}) & {ap} & {rc} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]
    _write("controls_paired.tex", L)


def ce_table(ce):
    cols = (("auc", "AUC", 3), ("auprc", "AUPRC", 3), ("bacct", "BAcc", 1), ("bbrier", "BBS$\\downarrow$", 3))
    L = ["\\begin{table*}[t]", "\\centering",
         "\\caption{Cross-entropy control (seeds $42$, $123$, $456$): \\base{} and \\model{} trained with "
         "label-smoothed cross-entropy (CE) beside the same three seeds under the asymmetric loss (ASL) of the main "
         "tables, and the paired difference \\model{} $-$ \\base{} under each loss.}",
         "\\label{tab:ce_control}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular}{@{}ll" + "c" * 4 + "@{}}", "\\toprule",
         "\\textbf{Dataset} & \\textbf{Model / loss} & " + " & ".join(f"\\textbf{{{c[1]}}}" for c in cols) + " \\\\",
         "\\midrule"]
    for ds in DS6:
        for m, tag, disp in (("conv_base", "", "\\base{}, ASL"), ("conv_base", "_ce", "\\base{}, CE"),
                             ("conv_lattice", "", "\\model{}, ASL"), ("conv_lattice", "_ce", "\\model{}, CE")):
            c = ce[(ds, m, tag)]
            L.append(f"{DSN[ds] if (m, tag) == ('conv_base', '') else ''} & {disp} & "
                     + " & ".join(pm_tex((r[k] for r in c.values()), d) for k, _, d in cols) + " \\\\")
        for tag, disp in (("", "$\\Delta$ under ASL"), ("_ce", "$\\Delta$ under CE")):
            row = [" ", disp]
            for k, _, d in cols:
                dd = paired_d(ce[(ds, "conv_lattice", tag)], ce[(ds, "conv_base", tag)], k)
                row.append(f"{signed_tex(mean(dd), d)} ({sum(x > 0 for x in dd)}/{len(dd)})")
            L.append(" & ".join(row) + " \\\\")
        L.append("\\midrule" if ds != DS6[-1] else "\\bottomrule")
    L += ["\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]
    _write("ce_control.tex", L)


def class_distribution_figure():
    """One small bar chart per dataset: share of every class in train / val / test."""
    colors = ("\\definecolor{vizblue}{HTML}{2a78d6}\\definecolor{vizorange}{HTML}{eb6834}"
              "\\definecolor{vizaqua}{HTML}{1baf7a}")
    L = [colors, "\\begin{tikzpicture}", "\\begin{groupplot}[group style={group size=2 by 3, horizontal sep=1.4cm, "
         "vertical sep=1.9cm}, width=0.5\\linewidth, height=4.2cm, ymin=0, every axis/.append style={ybar=0pt, bar width=2.6pt}, "
         "ylabel={share (\\%)}, ymajorgrids, grid style={gray!20}, axis line style={gray!60}, tick style={gray!60}, "
         "tick label style={font=\\scriptsize}, label style={font=\\footnotesize}, title style={font=\\footnotesize}, "
         "enlarge x limits=0.06, xticklabel style={rotate=45, anchor=east, font=\\tiny}]"]
    for i, ds in enumerate(DS6):
        r = run(ds, "conv_base", 42)
        yt, _, yv, _ = r["_y"]
        n = r["n"]
        tr = lc.train_counts(ds)
        shares = [100 * tr / tr.sum(), 100 * np.bincount(yv, minlength=n) / len(yv),
                  100 * np.bincount(yt, minlength=n) / len(yt)]
        names = CLASSES[ds]
        ticks = ",".join(str(j) for j in range(n))
        labels = ",".join("{" + x + "}" for x in names)
        L.append(f"\\nextgroupplot[title={{{DSN[ds]} ($n$ = {tr.sum():,} / {len(yv):,} / {len(yt):,})}}, "
                 f"xtick={{{ticks}}}, xticklabels={{{labels}}}" + (", legend to name=distlegend, legend columns=3"
                                                                   if i == 0 else "") + "]")
        for sh, col, lab in zip(shares, ("vizblue", "vizorange", "vizaqua"), ("train", "validation", "test")):
            coords = " ".join(f"({j},{v:.2f})" for j, v in enumerate(sh))
            L.append(f"\\addplot[fill={col}, draw=none] coordinates {{{coords}}};")
            if i == 0:
                L.append(f"\\addlegendentry{{{lab}}}")
    L += ["\\end{groupplot}", "\\end{tikzpicture}", "\\par\\smallskip\\ref{distlegend}"]
    with open(os.path.join(lc.ASSETS, "fig_class_distribution.tex"), "w") as fh:
        fh.write("% GENERATED by src/inspect/lattice_paper_numbers.py -- do not edit.\n" + "\n".join(L) + "\n")


# ------------------------------------------------------------------------- main ---

def rarest(ds):
    rows = {m: [] for m in CORE}
    info = None
    for s in SEEDS:
        rr = {m: run(ds, m, s) for m in CORE}
        if any(v is None for v in rr.values()):
            continue
        for m, r in rr.items():
            yt = r["_y"][0]
            counts = np.bincount(yt, minlength=r["n"])
            c = int(np.argmin(counts))
            info = (c, int(counts[c]), len(yt))
            rows[m].append(dict(ap=r["cap"][c], auc=r["cauc"][c], rec_tau=r["rec"][c], rec_arg=r["rec0"][c]))
    return info, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    cells = {}

    # ---- per-dataset cells (official splits and DermaMNIST-C) ---------------------------------
    for ds in DS6 + ("derma_c",):
        for m in LADDER + BASELINES + CTRL + GEO:
            c = cell(ds, m)
            if c:
                cells[(ds, m)] = c
                put_cell(ds, MK[m], c)
                for r in c.values():
                    assert r["epochs"] == 60, f"{ds} {m} s{r['seed']}: {r['epochs']} epochs"
        assert all((ds, m) in cells for m in CORE), ds

    # cross-check against the main generator (same dumps, same definitions)
    ref = {(r["dataset"], r["model"], int(r["seed"])): r for r in
           csv.DictReader(open(os.path.join(lc.AN, "all_runs.csv")))}
    checked = 0
    for (ds, m, s), r in ref.items():
        mine = run(ds, m, s)
        # tolerances = the rounding of all_runs.csv (%.5f, %.3f, %.2f)
        for k, kk, tol in (("auc", "auc", 6e-6), ("auprc", "auprc", 6e-6), ("bal_brier", "bbrier", 6e-6),
                           ("bacc_tau", "bacct", 6e-4), ("bacc_argmax", "bacc0", 6e-4), ("tau", "tau", 6e-3)):
            assert abs(float(r[k]) - mine[kk]) <= tol, (ds, m, s, k, r[k], mine[kk])
        checked += 1
    print(f"cross-checked {checked} runs against analysis/all_runs.csv")
    assert checked == 480

    # ---- paired per-dataset contrasts ----------------------------------------------------------
    pairs = [("conv_lattice", "conv_base"), ("conv_lattice", "conv_base_wide"), ("conv_lattice", "conv_lattice_k7_d1"),
             ("conv_lattice", "conv_lattice_k7_d2"), ("conv_lattice", "conv_lattice_k3_d4"),
             ("conv_lattice", "conv_lattice_k5_d4"), ("conv_lattice", "conv_lattice_56"),
             ("conv_base_wide", "conv_base"), ("latelocal", "conv_base"), ("latefold_ds", "latelocal"),
             ("latelocal_bn", "latelocal"), ("conv_base_ln", "conv_base"), ("conv_lattice_ln", "conv_lattice"),
             ("conv_lattice_ln", "conv_base_ln"), ("conv_lattice_pre", "conv_lattice"), ("conv_lattice2", "conv_lattice"),
             ("latefold_dp", "latefold_c"), ("latefold_dp", "latefold_d"), ("latefold_ds", "latefold_cs"),
             ("conv_lattice", "latefold_ds")]
    pairs += [(m, b) for m in CORE for b in BASELINES]
    for ds in DS6 + ("derma_c",):
        for a, b in pairs:
            if (ds, a) in cells and (ds, b) in cells:
                put_pair(ds, MK[a], MK[b], cells[(ds, a)], cells[(ds, b)])
        # per-class AUC / AP / recall of the two proposed models, and their difference
        for m in CORE:
            c = cells[(ds, m)]
            n = next(iter(c.values()))["n"]
            for j in range(n):
                N.put(f"{ds}.{MK[m]}.cauc.{j}", lc.fnum(mean(r["cauc"][j] for r in c.values()), 3))
                N.put(f"{ds}.{MK[m]}.cap.{j}", lc.fnum(mean(r["cap"][j] for r in c.values()), 3))
                N.put(f"{ds}.{MK[m]}.rec.{j}", lc.fnum(100 * mean(r["rec"][j] for r in c.values()), 1))
                N.put(f"{ds}.{MK[m]}.recarg.{j}", lc.fnum(100 * mean(r["rec0"][j] for r in c.values()), 1))
        a, b = cells[(ds, "conv_lattice")], cells[(ds, "conv_base")]
        n = next(iter(a.values()))["n"]
        cd = [mean(a[s]["cauc"][j] - b[s]["cauc"][j] for s in a) for j in range(n)]
        for j in range(n):
            N.put(f"{ds}.lat-base.cauc.{j}", lc.fsigned(cd[j], 3))
            N.put(f"{ds}.lat-base.rec.{j}", lc.fsigned(100 * mean(a[s]["rec"][j] - b[s]["rec"][j] for s in a), 1))
        N.put(f"{ds}.lat-base.cauc.npos", lc.fint(sum(x > 0 for x in cd)))
        N.put(f"{ds}.lat-base.cauc.nclasses", lc.fint(n))
        N.put(f"{ds}.lat-base.cauc.min", lc.fsigned(min(cd), 3))
        N.put(f"{ds}.lat-base.cauc.max", lc.fsigned(max(cd), 3))
        N.put(f"{ds}.lat-base.cauc.argmax", CLASSES[ds][int(np.argmax(cd))])
        # dataset facts read from the data and the dumps
        r0 = run(ds, "conv_base", 42)
        yt, _, yv, _ = r0["_y"]
        tr = lc.train_counts(ds)
        N.put(f"{ds}.ntrain", lc.fint(tr.sum()))
        N.put(f"{ds}.nval", lc.fint(len(yv)))
        N.put(f"{ds}.ntest", lc.fint(len(yt)))
        cnt = np.bincount(yt, minlength=n)
        for j in range(n):
            N.put(f"{ds}.ntestclass.{j}", lc.fint(cnt[j]))
            N.put(f"{ds}.testpct.{j}", lc.fnum(100 * cnt[j] / len(yt), 1))
        # best baseline (AUC seed mean) and its gap to each proposed model
        bm = max(BASELINES, key=lambda x: mean(r["auc"] for r in cells[(ds, x)].values()))
        N.put(f"{ds}.bestbase.name", BDISP[bm])
        for m in CORE:
            N.put(f"{ds}.{MK[m]}-bestbase.auc",
                  lc.fsigned(mean(r["auc"] for r in cells[(ds, m)].values())
                             - mean(r["auc"] for r in cells[(ds, bm)].values()), 3))

    # how many of the six official datasets the stage is ahead on all five seeds / on the mean
    allpos = [ds for ds in DS6 if all(x > 0 for x in paired_d(cells[(ds, "conv_lattice")], cells[(ds, "conv_base")], "auc"))]
    N.put("lat-base.auc.allseeds.count", lc.fint(len(allpos)))
    N.put("lat-base.auc.allseeds.list", ", ".join(DSN[d] for d in allpos))
    meanpos = [ds for ds in DS6 if mean(paired_d(cells[(ds, "conv_lattice")], cells[(ds, "conv_base")], "auc")) > 0]
    N.put("lat-base.auc.meanpos.count", lc.fint(len(meanpos)))
    nruns = sum(len(c) for (ds, m), c in cells.items() if ds in DS6 and m in LADDER + BASELINES)
    N.put("runs.paper", lc.fint(nruns))

    # ---- pooled tests and random effects (written by the generator / mixed-effects script) ------
    for t in csv.DictReader(open(os.path.join(lc.AN, "tests.csv"))):
        k = f"test.{MK[t['a']]}-{MK[t['b']]}.{t['metric']}"
        d = 1 if t["metric"] == "bacct" else 3
        N.put(k + ".d", lc.fsigned(float(t["delta"]), d))
        N.put(k + ".d4", lc.fsigned(float(t["delta"]), d + 1))
        N.put(k + ".agree", lc.fint(int(t["agree"])))
        N.put(k + ".n", lc.fint(int(t["n"])))
        N.put(k + ".p", lc.fp(float(t["p"])))
        N.put(k + ".ph", lc.fp(float(t["ph"])))
        N.put(k + ".r", lc.fsigned(float(t["r"]), 2))
        N.put(k + ".tost", lc.fp(float(t["tost"])))
    for t in csv.DictReader(open(os.path.join(lc.AN, "mixed_effects.csv"))):
        if t["a"] not in MK or t["b"] not in MK:
            continue
        k = f"re.{MK[t['a']]}-{MK[t['b']]}.{t['metric']}"
        d = 1 if t["metric"] == "bacct" else 3
        N.put(k + ".mu", lc.fsigned(float(t["mu"]), d))
        N.put(k + ".ci", lc.fci(float(t["ci_lo"]), float(t["ci_hi"]), d))
        N.put(k + ".p", lc.fp(float(t["p"])))
        N.put(k + ".ph", lc.fp(float(t["ph"])))

    # ---- uncertainty by source, rarest class ---------------------------------------------------
    unc, rare = {}, {}
    for ds in DS6 + ("derma_c",):
        unc[ds] = u = uncertainty(ds, args.boot, rng)
        for k in ("auc", "auprc"):
            for src in ("seeds", "test", "both"):
                N.put(f"{ds}.lat-base.{k}.ci{src}", lc.fci(*u[k][src], 3))
                N.put(f"{ds}.lat-base.{k}.ci{src}4", lc.fci(*u[k][src], 4))
        rare[ds] = info, rows = rarest(ds)
        N.put(f"{ds}.rare.idx", lc.fint(info[0]))
        N.put(f"{ds}.rare.n", lc.fint(info[1]))
        N.put(f"{ds}.rare.name", CLASSES[ds][info[0]])
        for m in CORE:
            for k in ("ap", "auc"):
                N.put(f"{ds}.{MK[m]}.rare.{k}", lc.fnum(mean(r[k] for r in rows[m]), 3))
            for k in ("rec_tau", "rec_arg"):
                N.put(f"{ds}.{MK[m]}.rare.{k.replace('_', '')}", lc.fnum(mean(r[k] for r in rows[m]), 2))
                N.put(f"{ds}.{MK[m]}.rare.{k.replace('_', '')}.sd", lc.fnum(sd(r[k] for r in rows[m]), 2))
        for k in ("ap", "auc", "rec_tau", "rec_arg"):
            d = [a[k] - b[k] for a, b in zip(rows["conv_lattice"], rows["conv_base"])]
            N.put(f"{ds}.lat-base.rare.{k.replace('_', '')}", lc.fsigned(mean(d), 3 if k in ("ap", "auc") else 2))
            N.put(f"{ds}.lat-base.rare.{k.replace('_', '')}.pos", lc.fint(sum(x > 0 for x in d)))
        print(f"{ds}: uncertainty and rarest class done")

    # ---- learning curves ----------------------------------------------------------------------
    curves = {}
    for ds in CURVE_DS:
        for m in CORE + BASELINES:
            for f in FRACS:
                curves[(ds, m, f)] = c = cell(ds, m, f"_f{f:02d}", seeds=CE_SEEDS)
                assert len(c) == 3, (ds, m, f)
                put_cell(ds, f"{MK[m]}.f{f}", c)
            curves[(ds, m, 100)] = cells[(ds, m)]
        for f in FRACS:
            put_pair(ds, f"lat.f{f}", f"base.f{f}", curves[(ds, "conv_lattice", f)], curves[(ds, "conv_base", f)],
                     metrics=("auc", "auprc", "bacct"))
            for b in BASELINES:
                put_pair(ds, f"base.f{f}", f"{MK[b]}.f{f}", curves[(ds, "conv_base", f)], curves[(ds, b, f)],
                         metrics=("auc",))
                put_pair(ds, f"lat.f{f}", f"{MK[b]}.f{f}", curves[(ds, "conv_lattice", f)], curves[(ds, b, f)],
                         metrics=("auc",))

    # ---- learning-rate search -----------------------------------------------------------------
    lrc, chosen = {}, {}
    for ds in LR_DS:
        for m in CORE + BASELINES:
            val = {}
            for lr in LRS:
                tag = "" if lr == "0.001" else f"_lr{lr.replace('.', 'p')}"
                lrc[(ds, m, lr)] = c = cell(ds, m, tag)
                assert len(c) == 5, (ds, m, lr)
                val[lr] = mean(r["val_auc"] for r in c.values())
                put_cell(ds, f"{MK[m]}.lr{lr.replace('.', 'p')}", c)
            best = max(val, key=val.get)
            chosen[(ds, m)] = best
            N.put(f"lr.{ds}.{MK[m]}.chosen", lc._m(LR_TEX[best]))
            N.put(f"lr.{ds}.{MK[m]}.chosenis1e3", "yes" if best == "0.001" else "no")
            ch = lrc[(ds, m, best)]
            N.put(f"lr.{ds}.{MK[m]}.auc", lc.fnum(mean(r["auc"] for r in ch.values()), 3))
            N.put(f"lr.{ds}.{MK[m]}.auc.pm", lc.fpm(mean(r["auc"] for r in ch.values()), sd(r["auc"] for r in ch.values()), 3))
            N.put(f"lr.{ds}.{MK[m]}.gain", lc.fsigned(mean(r["auc"] for r in ch.values())
                                                     - mean(r["auc"] for r in lrc[(ds, m, '0.001')].values()), 3))
        ch = {m: lrc[(ds, m, chosen[(ds, m)])] for m in CORE + BASELINES}
        for a in CORE:
            for b in BASELINES:
                put_pair(f"lr.{ds}", MK[a], MK[b], ch[a], ch[b], metrics=("auc",))
        put_pair(f"lr.{ds}", "lat", "base", ch["conv_lattice"], ch["conv_base"], metrics=("auc",))
        gaps = [mean(paired_d(ch[a], ch[b], "auc")) for a in CORE for b in BASELINES]
        N.put(f"lr.{ds}.propvsbase.min", lc.fsigned(min(gaps), 3))
        N.put(f"lr.{ds}.propvsbase.max", lc.fsigned(max(gaps), 3))
    gaps_all = [mean(paired_d(lrc[(ds, a, chosen[(ds, a)])], lrc[(ds, b, chosen[(ds, b)])], "auc"))
                for ds in LR_DS for a in CORE for b in BASELINES]
    N.put("lr.propvsbase.min", lc.fsigned(min(gaps_all), 3))
    N.put("lr.propvsbase.max", lc.fsigned(max(gaps_all), 3))
    n_core_1e3 = sum(chosen[(ds, m)] == "0.001" for ds in LR_DS for m in CORE)
    N.put("lr.core.chosen1e3.count", lc.fint(n_core_1e3))
    N.put("lr.base.changed.count", lc.fint(sum(chosen[(ds, b)] != "0.001" for ds in LR_DS for b in BASELINES)))

    # ---- cross-entropy control ----------------------------------------------------------------
    ce = {}
    for ds in DS6:
        for m in CORE:
            ce[(ds, m, "")] = {s: r for s, r in cells[(ds, m)].items() if s in CE_SEEDS}
            ce[(ds, m, "_ce")] = c = cell(ds, m, "_ce", seeds=CE_SEEDS)
            assert len(c) == 3, (ds, m)
            put_cell(ds, f"{MK[m]}.ce", c)
        put_pair(ds, "lat.ce", "base.ce", ce[(ds, "conv_lattice", "_ce")], ce[(ds, "conv_base", "_ce")])
        put_pair(ds, "lat.asl3", "base.asl3", ce[(ds, "conv_lattice", "")], ce[(ds, "conv_base", "")])
        put_pair(ds, "lat", "lat.ce", ce[(ds, "conv_lattice", "")], ce[(ds, "conv_lattice", "_ce")])
        put_pair(ds, "base", "base.ce", ce[(ds, "conv_base", "")], ce[(ds, "conv_base", "_ce")])
    pos_ce = [ds for ds in DS6 if mean(paired_d(ce[(ds, "conv_lattice", "_ce")], ce[(ds, "conv_base", "_ce")], "auc")) > 0]
    N.put("ce.lat-base.auc.meanpos.count", lc.fint(len(pos_ce)))

    # ---- calibration across datasets ----------------------------------------------------------
    worse = [ds for ds in DS6 if mean(paired_d(cells[(ds, "conv_lattice")], cells[(ds, "conv_base")], "bbrier")) > 0]
    N.put("lat-base.bbrier.worse.count", lc.fint(len(worse)))
    N.put("lat-base.bbrier.worse.list", ", ".join(DSN[d] for d in worse))
    worse = [ds for ds in DS6 if mean(paired_d(cells[(ds, "conv_lattice")], cells[(ds, "conv_base")], "ece")) > 0]
    N.put("lat-base.ece.worse.count", lc.fint(len(worse)))
    N.put("lat-base.ece.worse.list", ", ".join(DSN[d] for d in worse))

    # runtime macros: src/inspect/lattice_runtime_table.py (from the benchmark JSON)

    # ---- supplement facts: ranges over the ablation configurations, imbalance, laterality ------
    BNRELU = tuple(m for m in LADDER if m not in ("conv_base_ln", "conv_lattice_ln"))
    for ds in DS6:
        for grp, models in (("ladder", LADDER), ("ladderbn", BNRELU)):
            for k in ("auc", "auprc", "bbrier", "bacct", "bacc0", "train_loss"):
                v = [mean(r[k] for r in cells[(ds, m)].values()) for m in models]
                N.put(f"{ds}.{grp}.{k}.lo", lc.fnum(min(v), DEC[k]))
                N.put(f"{ds}.{grp}.{k}.hi", lc.fnum(max(v), DEC[k]))
            drop = [mean(r["val_auc"] - r["auc"] for r in cells[(ds, m)].values()) for m in models]
            N.put(f"{ds}.{grp}.drop.lo", lc.fnum(min(drop), 3))
            N.put(f"{ds}.{grp}.drop.hi", lc.fnum(max(drop), 3))
            rec = [mean(r["rec"][j] for r in cells[(ds, m)].values()) for m in models
                   for j in range(next(iter(cells[(ds, m)].values()))["n"])]
            N.put(f"{ds}.{grp}.rec.lo", lc.fnum(100 * min(rec), 1))
            N.put(f"{ds}.{grp}.rec.hi", lc.fnum(100 * max(rec), 1))
        tr = lc.train_counts(ds)
        N.put(f"{ds}.imb", lc.fnum(tr.max() / tr.min(), 1))
        N.put(f"{ds}.trainpct.min", lc.fnum(100 * tr.min() / tr.sum(), 1))
        N.put(f"{ds}.trainpct.max", lc.fnum(100 * tr.max() / tr.sum(), 1))
        for m in CORE:
            taus = [r["tau"] for r in cells[(ds, m)].values()]
            N.put(f"{ds}.{MK[m]}.tau.min", lc.fnum(min(taus), 2))
            N.put(f"{ds}.{MK[m]}.tau.max", lc.fnum(max(taus), 2))
        # one validation image as points of balanced accuracy (its smallest class)
        yv = run(ds, "conv_base", 42)["_y"][2]
        nv = next(iter(cells[(ds, "conv_base")].values()))["n"]
        N.put(f"{ds}.valstep", lc.fnum(100 / nv / np.bincount(yv, minlength=nv).min(), 1))
    # laterality on OrganSMNIST: per-seed recall of each side, and the correlation of the two sides
    # over every (configuration, seed) run of the ablation set
    for name, (l, r) in (("femur", (1, 2)), ("kidney", (4, 5)), ("lung", (7, 8))):
        for m in CORE:
            c = cells[("organs", m)]
            for side, j in (("l", l), ("r", r)):
                v = [100 * x["rec"][j] for x in c.values()]
                N.put(f"organs.{MK[m]}.{name}.{side}.min", lc.fnum(min(v), 1))
                N.put(f"organs.{MK[m]}.{name}.{side}.max", lc.fnum(max(v), 1))
        runs_all = [x for m in LADDER for x in cells[("organs", m)].values()]
        rho = np.corrcoef([x["rec"][l] for x in runs_all], [x["rec"][r] for x in runs_all])[0, 1]
        N.put(f"organs.{name}.corr", lc.fsigned(rho, 2))
        N.put(f"organs.{name}.corr.n", lc.fint(len(runs_all)))
        both = [100 * x["rec"][j] for m in LADDER for x in cells[("organs", m)].values() for j in (l, r)]
        N.put(f"organs.{name}.ladder.lo", lc.fnum(min(both), 1))
        N.put(f"organs.{name}.ladder.hi", lc.fnum(max(both), 1))
    N.put("ladder.count", lc.fint(len(LADDER)))
    N.put("ladderbn.count", lc.fint(len(BNRELU)))

    # ---- tables, figure, csv ------------------------------------------------------------------
    main_results_table(cells, unc)
    controls_stage_table(cells)
    controls_data_table(curves, lrc, chosen)
    controls_paired_table(unc, rare)
    ce_table(ce)
    class_distribution_figure()
    N.put("boot.B", lc.fint(args.boot))
    # run counts, from what was actually loaded
    loaded = [k for k, r in _RUN.items() if r is not None]
    cnt = lambda pred: sum(1 for k in loaded if pred(*k))  # noqa: E731
    N.put("runs.ce", lc.fint(cnt(lambda ds, m, s, t: t == "_ce")))
    N.put("runs.ctrl", lc.fint(cnt(lambda ds, m, s, t: t == "" and ds in DS6 and m in CTRL)))
    N.put("runs.geo", lc.fint(cnt(lambda ds, m, s, t: t == "" and ds in DS6 and m in GEO)))
    N.put("runs.dermac", lc.fint(cnt(lambda ds, m, s, t: t == "" and ds == "derma_c")))
    N.put("runs.curves", lc.fint(cnt(lambda ds, m, s, t: t.startswith("_f"))))
    N.put("runs.lr", lc.fint(cnt(lambda ds, m, s, t: t.startswith("_lr"))))
    N.put("runs.total", lc.fint(len(loaded)))
    N.put("runs.baselines", lc.fint(cnt(lambda ds, m, s, t: t == "" and ds in DS6 and m in BASELINES)))
    N.put("runs.ladder", lc.fint(cnt(lambda ds, m, s, t: t == "" and ds in DS6 and m in LADDER)))
    with open(os.path.join(lc.AN, "paper_numbers.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "model", "tag", "seed", "auc", "auprc", "bbrier", "ece", "bacc_argmax", "bacc_tau", "tau",
                    "val_auc", "train_loss", "best_epoch"])
        for (ds, m, s, tag), r in sorted(_RUN.items(), key=lambda kv: tuple(map(str, kv[0]))):
            if r is not None:
                w.writerow([ds, m, tag, s] + [f"{r[k]:.5f}" for k in ("auc", "auprc", "bbrier", "ece", "bacc0", "bacct",
                                                                     "tau", "val_auc", "train_loss")] + [r["best_ep"] + 1])
    print("wrote", N.write("numbers_results.tex"), f"({len(N.d)} numbers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
