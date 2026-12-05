#!/usr/bin/env python
"""Qualitative figures for the ConvLatticeNet paper: confusion matrices and ROC curves.

Writes, from the per-sample test/validation dumps under patch/<dataset>/ (the same dumps
src/inspect/make_lattice_tables.py reads):

    <paper>/assets/fig_confusion_<ds>.tex   row-normalised confusion matrices of conv_lattice
                                            and conv_base at the validation-tuned tau, summed
                                            over the five seeds (pgfplots matrix plots)
    <paper>/assets/fig_roc_<ds>.tex         per-class one-vs-rest ROC curves of both models
                                            for one seed, with the per-class AUC in the legend

tau is tuned exactly as in the tables (lattice_common.tuned: validation balanced accuracy, class
prior of the TRAINING split), so the hard decisions shown here are the ones the balanced-accuracy
columns are computed from. Nothing is retrained.

    python src/inspect/make_lattice_qualitative.py derma [--dumps patch] [--seed 42]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import threshold_sweep as ts  # noqa: E402
sys.path.insert(0, HERE)
import lattice_common as lc  # noqa: E402

PAPER = os.path.join(ROOT, "paper")
ASSETS = os.path.join(PAPER, "assets")
SEEDS = [42, 123, 456, 789, 1337]
TAU_MAX = 3.0

# Class names in alphabetical class-folder order (the order the dumps use); abbreviations as in
# the per-class figure of the paper.
CLASSES = {
    "derma": ["AKIEC", "BCC", "BKL", "DF", "NV", "MEL", "VASC"],
    "breast": ["malignant", "normal / benign"],
    "pneumonia": ["normal", "pneumonia"],
    "organs": ["bladder", "femur-L", "femur-R", "heart", "kidney-L", "kidney-R", "liver", "lung-L", "lung-R", "pancreas", "spleen"],
    "retina": ["grade 0", "grade 1", "grade 2", "grade 3", "grade 4"],
    "blood": ["basophil", "eosinophil", "erythroblast", "IG", "lymphocyte", "monocyte", "neutrophil", "platelet"],
}
DSN = {"derma": "DermaMNIST", "breast": "BreastMNIST", "pneumonia": "PneumoniaMNIST",
       "organs": "OrganSMNIST", "retina": "RetinaMNIST", "blood": "BloodMNIST"}
MODELS = [("conv_lattice", "\\model{}"), ("conv_base", "\\base{}")]


def load(dumps, ds, model, seed):
    tpath = os.path.join(dumps, ds, f"{ds}_{model}_s{seed}_test", "confusion_matrix.csv")
    vpath = os.path.join(dumps, ds, f"{ds}_{model}_s{seed}_val", "confusion_matrix.csv")
    if not (os.path.exists(tpath) and os.path.exists(vpath)):
        return None
    yt, pt = ts._read(tpath)
    yv, pv = ts._read(vpath)
    n_cls = pt.shape[1]
    tau, pred = lc.tuned(ds, yt, pt, yv, pv)       # training prior, as in every table
    return dict(yt=yt, pt=pt, pred=pred, tau=tau, n_cls=n_cls)


def roc_curve(y_bin, score, n_pts=60):
    """ROC points (fpr, tpr) at n_pts evenly spaced thresholds over the score range, plus AUC."""
    order = np.argsort(-score)
    y = y_bin[order]
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    tpr = tps / max(tps[-1], 1)
    fpr = fps / max(fps[-1], 1)
    auc = float(np.trapezoid(tpr, fpr))
    idx = np.unique(np.linspace(0, len(y) - 1, n_pts).astype(int))
    pts = [(0.0, 0.0)] + [(float(fpr[i]), float(tpr[i])) for i in idx] + [(1.0, 1.0)]
    return pts, auc


def confusion_tex(ds, runs):
    names = CLASSES[ds]
    n = len(names)
    panels = []
    for (model, disp), rs in zip(MODELS, runs):
        cm = np.zeros((n, n), dtype=int)
        for r in rs:
            for t, p in zip(r["yt"], r["pred"]):
                cm[t, p] += 1
        row = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100.0
        cells = []
        for i in range(n):
            for j in range(n):
                cells.append(f"({j},{n - 1 - i}) [{row[i, j]:.1f}]")
        ticks = ",".join(str(k) for k in range(n))
        xlabels = ",".join("{" + s + "}" for s in names)
        ylabels = ",".join("{" + s + "}" for s in reversed(names))
        panels.append(
            "\\begin{subfigure}[b]{0.49\\linewidth}\\centering\n"
            "\\begin{tikzpicture}\n"
            f"\\begin{{axis}}[width=\\linewidth, height=\\linewidth, enlargelimits=false, axis on top, "
            f"colormap={{bluegrad}}{{color=(white) color=(vizblue!55)}}, point meta min=0, point meta max=100, "
            f"xtick={{{ticks}}}, xticklabels={{{xlabels}}}, ytick={{{ticks}}}, yticklabels={{{ylabels}}}, "
            "x tick label style={rotate=45, anchor=east, font=\\scriptsize}, y tick label style={font=\\scriptsize}, "
            "xlabel={Predicted class}, ylabel={True class}, label style={font=\\footnotesize}, "
            "nodes near coords={\\pgfmathprintnumber[fixed, precision=0]{\\pgfplotspointmeta}}, "
            "nodes near coords style={font=\\tiny, anchor=center, text=black}]\n"
            f"\\addplot[matrix plot*, mesh/cols={n}, point meta=explicit] coordinates {{{' '.join(cells)}}};\n"
            "\\end{axis}\n\\end{tikzpicture}\n"
            f"\\caption{{{disp}}}\n\\end{{subfigure}}"
        )
    return ("% generated by src/inspect/make_lattice_qualitative.py -- do not edit\n"
            "\\definecolor{vizblue}{HTML}{2a78d6}\n" + "\\hfill\n".join(panels) + "\n")


def roc_tex(ds, runs_seed, seed):
    names = CLASSES[ds]
    palette = ["vizblue", "vizorange", "vizaqua", "vizyellow", "vizmagenta", "vizgreen", "vizviolet", "black"]
    panels = []
    for (model, disp), r in zip(MODELS, runs_seed):
        plots = []
        for c, name in enumerate(names):
            pts, auc = roc_curve((r["yt"] == c).astype(int), r["pt"][:, c])
            coords = " ".join(f"({x:.4f},{y:.4f})" for x, y in pts)
            plots.append(f"\\addplot[{palette[c % len(palette)]}, line width=1pt, no markers] coordinates {{{coords}}};\n"
                         f"\\addlegendentry{{{name} ({auc:.3f})}}")
        macro = np.mean([roc_curve((r["yt"] == c).astype(int), r["pt"][:, c])[1] for c in range(len(names))])
        panels.append(
            "\\begin{subfigure}[b]{0.49\\linewidth}\\centering\n"
            "\\begin{tikzpicture}\n"
            "\\begin{axis}[width=\\linewidth, height=0.9\\linewidth, xmin=0, xmax=1, ymin=0, ymax=1.02, "
            "xlabel={False positive rate}, ylabel={True positive rate}, label style={font=\\footnotesize}, "
            "tick label style={font=\\scriptsize}, grid=major, grid style={black!10}, "
            "legend style={at={(0.98,0.02)}, anchor=south east, font=\\tiny, draw=black!30, fill=white, fill opacity=0.9, text opacity=1}, legend cell align=left]\n"
            "\\addplot[black!40, dashed, no markers] coordinates {(0,0) (1,1)};\n"
            + "\n".join(plots) +
            "\n\\end{axis}\n\\end{tikzpicture}\n"
            f"\\caption{{{disp}, macro AUC {macro:.3f}}}\n\\end{{subfigure}}"
        )
    colors = ("\\definecolor{vizblue}{HTML}{2a78d6}\\definecolor{vizorange}{HTML}{eb6834}\\definecolor{vizaqua}{HTML}{1baf7a}"
              "\\definecolor{vizyellow}{HTML}{eda100}\\definecolor{vizmagenta}{HTML}{d63384}\\definecolor{vizgreen}{HTML}{2e8b57}"
              "\\definecolor{vizviolet}{HTML}{7b5ea7}\n")
    return ("% generated by src/inspect/make_lattice_qualitative.py -- do not edit\n" + colors
            + "\\hfill\n".join(panels) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="+", help="short dataset keys, e.g. derma blood")
    ap.add_argument("--dumps", default=os.path.join(ROOT, "patch"), help="root holding <ds>/<run>_test dirs")
    ap.add_argument("--seed", type=int, default=42, help="seed shown in the ROC figure")
    ap.add_argument("--assets", default=ASSETS)
    a = ap.parse_args()
    for ds in a.dataset:
        runs = []
        for model, _ in MODELS:
            rs = [load(a.dumps, ds, model, s) for s in SEEDS]
            rs = [r for r in rs if r is not None]
            if not rs:
                sys.exit(f"no dumps for {ds}/{model} under {a.dumps}")
            runs.append(rs)
        os.makedirs(a.assets, exist_ok=True)
        with open(os.path.join(a.assets, f"fig_confusion_{ds}.tex"), "w") as f:
            f.write(confusion_tex(ds, runs))
        seed_runs = [load(a.dumps, ds, model, a.seed) for model, _ in MODELS]
        if all(r is not None for r in seed_runs):
            with open(os.path.join(a.assets, f"fig_roc_{ds}.tex"), "w") as f:
                f.write(roc_tex(ds, seed_runs, a.seed))
        for (model, _), rs in zip(MODELS, runs):
            print(f"{ds}/{model}: {len(rs)} seeds, tau = {[round(r['tau'], 2) for r in rs]}")


if __name__ == "__main__":
    main()
