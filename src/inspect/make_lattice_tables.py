#!/usr/bin/env python3
"""Aggregate the patchnet ladder runs (patch/<dataset>/) and emit the LaTeX tables,
pgfplots figures and stats report for

    paper/

    <venv>/bin/python src/inspect/make_lattice_tables.py

Every metric is computed here from the raw per-sample dumps
    patch/<ds>/<ds>_<model>_s<seed>_test/confusion_matrix.csv   (y_true, y_prob)
    patch/<ds>/<ds>_<model>_s<seed>_val/confusion_matrix.csv    (tau tuned here)
    patch/<ds>/<ds>_<model>_s<seed>/summary.csv                 (training log)
with the metric functions of tools/threshold_sweep.py, imported and not re-derived,
exactly as paper/build_tables.py does, so the two cannot disagree.

Statistics follow the protocol of the sibling paper (src/inspect/make_study_tables.py
on the exp-norm branch): paired two-sided Wilcoxon signed-rank tests on runs matched
on (dataset, seed), exact for n <= 30, Holm-Bonferroni over the whole family, TOST
equivalence at +-0.01 AUC / AUPRC / balanced Brier and +-1 point balanced accuracy,
matched-pairs rank-biserial r. Cells report mean +- sample std (ddof=1) over seeds.
The mechanical win/tie/loss call of the draft (gap vs summed half-range) is kept in
the head-to-head and padding tables, labelled as a heuristic.

A dataset without a patch/<ds> directory (RetinaMNIST, BloodMNIST while they run)
produces NO file, so the \\IfFileExists fallbacks in sn-article.tex show. The same
holds for tables/baselines_*.tex until the published baselines have run.

Writes  <paper>/tables/*.tex, <paper>/assets/fig_*.tex,
        <paper>/analysis/{all_runs.csv,tests.csv,stats.md}
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import statistics as st
import sys
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import threshold_sweep as ts  # noqa: E402
sys.path.insert(0, HERE)
from caption_top import caption_on_top  # noqa: E402

RESULTS = os.path.join(REPO, "patch")
PAPER = os.path.join(REPO, "paper")
TAB, ASSETS, AN = (os.path.join(PAPER, d) for d in ("tables", "assets", "analysis"))
for d in (TAB, ASSETS, AN):
    os.makedirs(d, exist_ok=True)

TAU_MAX = 3.0
SEEDS = (42, 123, 456, 789, 1337)

# key, display, class names in torchvision ImageFolder (alphabetical folder) order
DATASETS = [
    ("derma", "DermaMNIST",
     ["actinic keratoses / intraepithelial carcinoma", "basal cell carcinoma",
      "benign keratosis-like lesions", "dermatofibroma", "melanocytic nevi", "melanoma",
      "vascular lesions"]),
    ("breast", "BreastMNIST", ["malignant", "normal / benign"]),
    ("pneumonia", "PneumoniaMNIST", ["normal", "pneumonia"]),
    ("organs", "OrganSMNIST",
     ["bladder", "femur-left", "femur-right", "heart", "kidney-left", "kidney-right",
      "liver", "lung-left", "lung-right", "pancreas", "spleen"]),
    ("retina", "RetinaMNIST", ["grade 0", "grade 1", "grade 2", "grade 3", "grade 4"]),
    ("blood", "BloodMNIST",
     ["basophil", "eosinophil", "erythroblast", "immature granulocytes", "lymphocyte",
      "monocyte", "neutrophil", "platelet"]),
]
DSN = {k: n for k, n, _ in DATASETS}
MAJORITY_GUARD = {"derma": (4, 0.60, 0.75), "breast": (1, 0.65, 0.80), "pneumonia": (1, 0.55, 0.70),
                  "organs": (6, 0.18, 0.30)}

# key, display, params@2cls (pinned by src/models/patchnet/preflight.py), head_in, rung description
MODELS = [
    ("conv_base", "conv\\_base", 85_338, 80, "plain $3\\times3$ conv / BN / ReLU, MaxBlurPool, GAP head"),
    ("latelocal", "latelocal", 48_922, 64, "dense $64{\\to}80$ stage $\\to$ two separable $64{\\to}64$ blocks, local $3\\times3$ (GN, Hardswish)"),
    ("latefold_ds", "latefold\\_ds", 55_450, 64, "spatial kernel $\\to$ $7\\times7$ dilation-4, zero-padded, shared"),
    ("latefold_cs", "latefold\\_cs", 55_450, 64, "same kernel, wraparound (circulant)"),
    ("latefold_dp", "latefold\\_dp", 80_026, 64, "latefold\\_ds + per-(feature, cell) norm affines"),
    ("latefold_c", "latefold\\_c", 135_322, 64, "per-cell $3\\times3$ kernels and affines, circulant"),
    ("latefold_d", "latefold\\_d", 135_322, 64, "per-cell $3\\times3$ kernels and affines, zero-padded"),
    ("conv_lattice", "conv\\_lattice", 96_858, 80, "conv\\_base + one shared lattice stage at 80, after the dense stage"),
    ("conv_lattice_pre", "conv\\_lattice\\_pre", 93_530, 80, "conv\\_base + one shared lattice stage at 64, before the dense stage"),
    ("conv_lattice2", "conv\\_lattice2", 108_378, 80, "conv\\_base + two shared lattice stages at 80"),
    ("latelocal_bn", "latelocal\\_bn", 48_922, 64, "diagnostic: latelocal with BatchNorm + ReLU"),
    ("conv_base_ln", "conv\\_base\\_ln", 85_338, 80, "diagnostic: conv\\_base with GroupNorm(1) + GELU in the dense stages"),
    ("conv_lattice_ln", "conv\\_lattice\\_ln", 96_858, 80, "diagnostic: conv\\_lattice with GroupNorm(1) + GELU in the dense stages"),
]
MN = {k: d for k, d, *_ in MODELS}
NC = {k: len(names) for k, _, names in DATASETS}   # class count per dataset
PROPOSED = ("conv_base", "conv_lattice")
# Published lightweight baselines (src/models/baselines/small.py); rows appear only once run.
BASELINES = [("shufflenet_v2_x05", "ShuffleNetV2 $\\times0.5$"), ("squeezenet1_1", "SqueezeNet 1.1"),
             ("mobilenetv3_small", "MobileNetV3-Small")]

# Yang et al., MedMNIST v2, Sci. Data 9:41 (2022), Table 3 (AUC / ACC), transcribed once.
REFERENCE = {
    "methods": ["ResNet-18 (28)", "ResNet-18 (224)", "ResNet-50 (28)", "ResNet-50 (224)",
                "auto-sklearn", "AutoKeras", "Google AutoML Vision"],
    "derma":     [(0.917, 0.735), (0.920, 0.754), (0.913, 0.735), (0.912, 0.731), (0.902, 0.719), (0.915, 0.749), (0.914, 0.768)],
    "breast":    [(0.901, 0.863), (0.891, 0.833), (0.857, 0.812), (0.866, 0.842), (0.836, 0.803), (0.871, 0.831), (0.919, 0.861)],
    "pneumonia": [(0.944, 0.854), (0.956, 0.864), (0.948, 0.854), (0.962, 0.884), (0.942, 0.855), (0.947, 0.878), (0.991, 0.946)],
    "organs":    [(0.972, 0.782), (0.974, 0.778), (0.972, 0.770), (0.975, 0.785), (0.945, 0.672), (0.974, 0.813), (0.964, 0.749)],
    "retina":    [(0.717, 0.524), (0.710, 0.493), (0.726, 0.528), (0.716, 0.511), (0.690, 0.515), (0.719, 0.503), (0.750, 0.531)],
    "blood":     [(0.998, 0.958), (0.998, 0.963), (0.997, 0.956), (0.997, 0.950), (0.984, 0.878), (0.998, 0.961), (0.998, 0.966)],
    "organ_planes": {"OrganAMNIST (axial)": (0.998, 0.951), "OrganCMNIST (coronal)": (0.994, 0.920),
                     "OrganSMNIST (sagittal)": (0.974, 0.778)},
}


# Published results at 224 beyond the v2 benchmark, transcribed once from the cited papers.
# Each row: (name, bib key, params, initialisation, seeds, values). values maps dataset key to
# (AUC, ACC); None = not reported. pct=True means the source prints percentages, divided by
# 100 at render time so every cell in the table reads as a fraction.
#   doerrich2025medmnistplus: Supplementary Tables S1/S2/S4 (Blood/Breast/Derma) and the
#     per-dataset result tables in the paper's repository (Pneumonia, OrganS, Retina);
#     224x224, end-to-end, ImageNet-1k initialisation, mean of 3 seeds. Parameter counts
#     are the standard architectures' (as listed in Wu & Papiez, Appendix A).
#   wu2025foundation: Table 1 / Appendix C, 224x224, end-to-end fine-tuning, 15,000
#     iterations, mean of 3 runs; params from Appendix A.
#   lee2026medlit: Table 2, 224x224, single run (stated as a limitation by the authors);
#     MedLiT-nano is MAE-pretrained on the pooled MedMNIST train splits, MedLiT-seed on
#     ImageNet then MedMNIST.
#   ferdous2025mednet: Table 1, 224x224 rows, "with CBAM", mean of 3 runs; initialisation
#     not stated; only DermaMNIST and BloodMNIST of our six.
#   afrin2026medspectralnet: Table 3, accuracy only; ImageNet-pretrained ResNet-18 backbone;
#     training resolution and seeds not stated.
PUBLISHED = [
    ("pre", "ResNet-18", "doerrich2025medmnistplus", "11.7M", "ImageNet-1k", "3", True,
     {"derma": (95.27, 82.33), "breast": (89.94, 87.18), "pneumonia": (98.04, 91.13),
      "organs": (97.86, 81.24), "retina": (83.16, 61.50), "blood": (99.92, 98.94)}),
    ("pre", "DenseNet-121", "doerrich2025medmnistplus", "8.0M", "ImageNet-1k", "3", True,
     {"derma": (96.26, 84.74), "breast": (89.67, 87.39), "pneumonia": (97.41, 88.94),
      "organs": (98.11, 81.80), "retina": (82.90, 61.75), "blood": (99.95, 99.02)}),
    ("pre", "ViT-B/16", "doerrich2025medmnistplus", "86.6M", "ImageNet-1k", "3", True,
     {"derma": (96.28, 82.31), "breast": (86.18, 83.76), "pneumonia": (96.33, 86.11),
      "organs": (98.31, 82.50), "retina": (78.58, 55.08), "blood": (99.93, 98.43)}),
    ("pre", "ResNet-18", "wu2025foundation", "11.7M", "ImageNet-1k", "3", True,
     {"derma": (96.62, 86.05), "breast": (92.47, 89.74), "pneumonia": (97.90, 91.61),
      "organs": (97.52, 84.81), "retina": (80.55, 62.33), "blood": (99.93, 98.81)}),
    ("pre", "DINOv2 ViT-B/14", "wu2025foundation", "86.6M", "LVD-142M", "3", True,
     {"derma": (98.92, 92.02), "breast": (92.00, 90.81), "pneumonia": (99.24, 90.81),
      "organs": (98.41, 84.46), "retina": (89.26, 70.50), "blood": (99.94, 99.06)}),
    ("light", "MedLiT-nano", "lee2026medlit", "0.7M", "MAE, MedMNIST", "1", False,
     {"derma": (0.925, 0.774), "breast": (0.839, 0.840), "pneumonia": (0.955, 0.853),
      "organs": (0.969, 0.773), "retina": (0.744, 0.550), "blood": (0.998, 0.973)}),
    ("light", "MedLiT-seed", "lee2026medlit", "2.1M", "ImageNet + MAE", "1", False,
     {"derma": (0.965, 0.830), "breast": (0.918, 0.897), "pneumonia": (0.985, 0.891),
      "organs": (0.982, 0.816), "retina": (0.801, 0.598), "blood": (0.999, 0.986)}),
    ("light", "MedNet (CBAM)", "ferdous2025mednet", "3.27M", "not stated", "3", False,
     {"derma": (0.951, 0.813), "blood": (0.996, 0.978)}),
    ("light", "MedSpectralNet", "afrin2026medspectralnet", "8.5M", "ImageNet (backbone)", "n/s", True,
     {"derma": (None, 78.4), "breast": (None, 86.5), "pneumonia": (None, 94.2),
      "organs": (None, 83.1), "blood": (None, 98.0)}),
]


# ------------------------------------------------------------------ loading ---

def params_for(key: str, n_cls: int) -> int:
    for k, _, p2, head_in, _ in MODELS:
        if k == key:
            return p2 + (head_in + 1) * (n_cls - 2)
    raise KeyError(key)


from lattice_common import train_prior  # noqa: E402  (shared with every other paper script)


def load_run(ds: str, model: str, seed: int) -> dict | None:
    exp = f"{ds}_{model}_s{seed}"
    tpath = os.path.join(RESULTS, ds, f"{exp}_test", "confusion_matrix.csv")
    vpath = os.path.join(RESULTS, ds, f"{exp}_val", "confusion_matrix.csv")
    if not (os.path.exists(tpath) and os.path.exists(vpath)):
        return None
    yt, pt = ts._read(tpath)
    yv, pv = ts._read(vpath)
    if pt is None or pv is None:
        return None
    n_cls = pt.shape[1]
    # Logit adjustment uses the TRAINING-split prior (Menon et al.); tau is still tuned on val.
    prior = train_prior(ds, n_cls)
    tau = ts._tune_tau(yv, pv, prior, n_cls, TAU_MAX)
    auc, apr = ts._auc_ap(yt, pt, n_cls)
    if n_cls == 2:
        # binary AUPRC with the MINORITY class as positive (breast malignant, pneumonia normal);
        # with index 1 it was the majority class and sat near its prevalence ceiling
        minority = int(np.argmin(np.bincount(yt, minlength=2)))
        apr = average_precision_score(yt == minority, pt[:, minority])
    bb = ts._balanced_brier(yt, pt, n_cls)
    b0, _ = ts._bacc(yt, np.argmax(pt, axis=1), n_cls)
    bt, rec = ts._bacc(yt, ts._adjusted_pred(pt, prior, tau), n_cls)
    # Plain argmax accuracy, kept ONLY for the published-comparison table: the MedMNIST
    # benchmark reports AUC / ACC at the argmax, so that is the convention our two rows
    # must follow there. Everywhere else the paper reports balanced accuracy at tau.
    acc = float(np.mean(np.argmax(pt, axis=1) == yt))
    cls_auc = [roc_auc_score(yt == c, pt[:, c]) if 0 < (yt == c).sum() < len(yt) else np.nan
               for c in range(n_cls)]
    val_auc, _ = ts._auc_ap(yv, pv, n_cls)
    log = os.path.join(RESULTS, ds, exp, "summary.csv")
    train_loss = best_ep = np.nan
    if os.path.exists(log):
        rows = list(csv.DictReader(open(log)))
        if rows:
            train_loss = float(rows[-1]["train_loss"])
            best_ep = int(np.argmax([float(r["eval_auc_roc"]) for r in rows]))
    return dict(ds=ds, model=model, seed=seed, n_cls=n_cls, auc=auc, auprc=apr, bbrier=bb, acc=acc,
                bacc0=100 * b0, bacct=100 * bt, tau=tau, recall=rec, cls_auc=cls_auc,
                val_auc=val_auc, train_loss=train_loss, best_ep=best_ep, y_test=yt, y_val=yv)


def load_dataset(ds: str) -> dict[str, list[dict]] | None:
    if not os.path.isdir(os.path.join(RESULTS, ds)):
        return None
    runs = {}
    for m in [k for k, *_ in MODELS] + [k for k, _ in BASELINES]:
        rs = [r for s in SEEDS if (r := load_run(ds, m, s)) is not None]
        if rs:
            runs[m] = rs
    return runs or None


def check_classes(ds: str, runs: dict, names: list[str]) -> np.ndarray:
    r0 = next(iter(runs.values()))[0]
    assert r0["n_cls"] == len(names), f"{ds}: {r0['n_cls']} classes in dumps, {len(names)} names"
    freq = np.bincount(r0["y_test"], minlength=r0["n_cls"]) / len(r0["y_test"])
    if ds in MAJORITY_GUARD:
        idx, lo, hi = MAJORITY_GUARD[ds]
        assert int(np.argmax(freq)) == idx and lo <= freq[idx] <= hi, (
            f"{ds}: majority class is index {int(np.argmax(freq))}; expected {idx} ({names[idx]})")
    return freq


ALL = {ds: load_dataset(ds) for ds, *_ in DATASETS}
PRESENT = [ds for ds, *_ in DATASETS if ALL[ds] is not None]
R = [r for ds in PRESENT for rs in ALL[ds].values() for r in rs]
print("datasets present:", PRESENT, "| runs:", len(R))

with open(os.path.join(AN, "all_runs.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "model", "seed", "auc", "auprc", "bal_brier", "bacc_argmax", "bacc_tau", "tau",
                "val_auc", "train_loss", "best_epoch"])
    for r in R:
        w.writerow([r["ds"], r["model"], r["seed"], f"{r['auc']:.5f}", f"{r['auprc']:.5f}", f"{r['bbrier']:.5f}",
                    f"{r['bacc0']:.3f}", f"{r['bacct']:.3f}", f"{r['tau']:.2f}", f"{r['val_auc']:.5f}",
                    f"{r['train_loss']:.4f}", r["best_ep"]])


# ------------------------------------------------------------------- stats ----

def mean(v):
    v = list(v)
    return sum(v) / len(v)


def sd(v):
    v = list(v)
    return st.stdev(v) if len(v) > 1 else 0.0


def hr(v):
    v = list(v)
    return (max(v) - min(v)) / 2 if len(v) > 1 else 0.0


def ms(v, d=3):
    v = [x for x in v if not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return "--"
    return f"{mean(v):.{d}f}{{\\scriptsize$\\pm${sd(v):.{d}f}}}"


def _norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def wilcoxon(d):
    """Two-sided Wilcoxon signed-rank on paired differences; exact by DP for n<=30 with
    integer ranks, normal approximation with tie correction otherwise.
    Returns (p, W+, W-, rank-biserial r)."""
    d = [x for x in d if x != 0.0]
    n = len(d)
    if n == 0:
        return 1.0, 0, 0, 0.0
    srt = sorted(range(n), key=lambda i: abs(d[i]))
    rk = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[srt[j + 1]]) == abs(d[srt[i]]):
            j += 1
        avg = (i + j + 2) / 2
        for k in range(i, j + 1):
            rk[srt[k]] = avg
        i = j + 1
    wp = sum(r for r, x in zip(rk, d) if x > 0)
    wm = sum(r for r, x in zip(rk, d) if x < 0)
    W = min(wp, wm)
    tot = n * (n + 1) / 2
    rb = (wp - wm) / tot
    if n <= 30 and all(float(r).is_integer() for r in rk):
        counts = {0: 1}
        for r in rk:
            r = int(r)
            new = defaultdict(int)
            for s, c in counts.items():
                new[s] += c
                new[s + r] += c
            counts = new
        le = sum(c for s, c in counts.items() if s <= W)
        p = min(1.0, 2 * le / 2 ** n)
    else:
        from collections import Counter
        ties = Counter(rk)
        t_corr = sum(t ** 3 - t for t in ties.values()) / 48
        mu = tot / 2
        var = n * (n + 1) * (2 * n + 1) / 24 - t_corr
        z = (W - mu + 0.5) / math.sqrt(var) if var > 0 else 0.0
        p = min(1.0, 2 * _norm_cdf(z))
    return p, wp, wm, rb


def _betacf(a, b, x):
    MAXIT, EPS, FPMIN = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > FPMIN else FPMIN)
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > FPMIN else FPMIN)
        c = 1 + aa / (c if abs(c) > FPMIN else FPMIN)
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > FPMIN else FPMIN)
        c = 1 + aa / (c if abs(c) > FPMIN else FPMIN)
        de = d * c
        h *= de
        if abs(de - 1) < EPS:
            break
    return h


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    p = 0.5 * _betainc(df / 2, 0.5, x)
    return 1 - p if t > 0 else p


def tost(d, margin):
    n = len(d)
    if n < 3:
        return 1.0
    m = mean(d)
    s = st.stdev(d)
    if s == 0:
        return 0.0 if abs(m) < margin else 1.0
    se = s / math.sqrt(n)
    p1 = 1 - t_cdf((m + margin) / se, n - 1)
    p2 = t_cdf((m - margin) / se, n - 1)
    return max(p1, p2)


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    out = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        out[i] = min(1.0, run)
    return out


def verdict(a, b, key="auc"):
    """Draft heuristic: b vs a; win/loss only if |gap| exceeds the summed half-ranges."""
    va, vb = [r[key] for r in a], [r[key] for r in b]
    gap = mean(vb) - mean(va)
    noise = hr(va) + hr(vb)
    if gap > noise:
        return "win", gap
    if -gap > noise:
        return "loss", gap
    return "tie", gap


# metric key, table label, TOST margin, decimals
METRICS = [("auc", "AUC", 0.01, 4), ("auprc", "AUPRC", 0.01, 4), ("bacct", "Bal.\\ acc.\\ @$\\tau$ (pp)", 1.0, 2),
           ("bbrier", "Bal.\\ Brier", 0.01, 4)]

TESTS = []


def paired(model_a, model_b, label, family):
    """model_a minus model_b, matched on (dataset, seed) over every present dataset."""
    for mk, mname, margin, dec in METRICS:
        d = []
        for ds in PRESENT:
            ra = {r["seed"]: r for r in ALL[ds].get(model_a, [])}
            rb = {r["seed"]: r for r in ALL[ds].get(model_b, [])}
            d += [ra[s][mk] - rb[s][mk] for s in ra if s in rb]
        if len(d) < 3:
            continue
        p, wp, wm, rb_ = wilcoxon(d)
        TESTS.append(dict(family=family, contrast=label, a=model_a, b=model_b, metric=mk, mname=mname, n=len(d),
                          delta=mean(d), sdd=sd(d), p=p, r=rb_, tost=tost(d, margin), margin=margin, dec=dec,
                          agree=sum(1 for x in d if x != 0 and (x > 0) == (mean(d) > 0))))


paired("conv_lattice", "conv_base", "conv\\_lattice vs conv\\_base", "RQ2")
paired("latelocal", "conv_base", "rung 1: latelocal vs conv\\_base", "RQ3")
paired("latefold_ds", "latelocal", "rung 2: latefold\\_ds vs latelocal", "RQ3")
paired("latelocal_bn", "latelocal", "latelocal\\_bn vs latelocal", "RQ3")
paired("conv_base_ln", "conv_base", "conv\\_base\\_ln vs conv\\_base", "RQ3")
paired("conv_lattice_ln", "conv_lattice", "conv\\_lattice\\_ln vs conv\\_lattice", "RQ3")
paired("conv_lattice_pre", "conv_lattice", "conv\\_lattice\\_pre vs conv\\_lattice", "RQ3")
paired("conv_lattice2", "conv_lattice", "conv\\_lattice2 vs conv\\_lattice", "RQ3")
paired("latefold_dp", "latefold_c", "latefold\\_dp vs latefold\\_c", "RQ3")
paired("latefold_dp", "latefold_d", "latefold\\_dp vs latefold\\_d", "RQ3")
paired("latefold_ds", "latefold_cs", "latefold\\_ds vs latefold\\_cs (zero-pad vs circulant)", "RQ3")
paired("conv_lattice", "latefold_ds", "conv\\_lattice vs latefold\\_ds", "RQ3")
# Holm within each contrast, over its four metrics: every contrast tests one stated design
# decision, and the four metrics are that decision's outcomes. (A single family over all 48
# tests mixed unrelated questions and was conservative without a reason.)
for label in dict.fromkeys(t["contrast"] for t in TESTS):
    fam = [t for t in TESTS if t["contrast"] == label]
    for t, q in zip(fam, holm([t["p"] for t in fam])):
        t["ph"] = q
with open(os.path.join(AN, "tests.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["family", "contrast", "a", "b", "metric", "n", "delta", "sdd", "agree", "p", "ph", "r", "tost", "margin"])
    w.writeheader()
    for t in TESTS:
        w.writerow({k: (f"{t[k]:.5g}" if isinstance(t[k], float) else t[k]) for k in w.fieldnames})
print("tests:", len(TESTS))

# per-dataset primary contrast (not in the Holm family; n=5 exact tests cannot reach 0.05)
PERDS = []
for ds in PRESENT:
    ra = {r["seed"]: r for r in ALL[ds].get("conv_lattice", [])}
    rb = {r["seed"]: r for r in ALL[ds].get("conv_base", [])}
    for mk, mname, margin, dec in METRICS:
        d = [ra[s][mk] - rb[s][mk] for s in ra if s in rb]
        if len(d) >= 3:
            p, _, _, rb_ = wilcoxon(d)
            PERDS.append(dict(ds=ds, metric=mk, n=len(d), delta=mean(d), p=p, r=rb_, tost=tost(d, margin)))


# ------------------------------------------------------------------- tables ---

def _booktabs(text):
    """Springer table style: no vertical rules; \\toprule / \\midrule / \\bottomrule instead of \\hline."""
    text = re.sub(r'(\\begin\{tabular\}\{)([^}]*)\}', lambda m: m.group(1) + m.group(2).replace('|', '') + '}', text)
    out, in_tab, first = [], False, True
    for l in text.split("\n"):
        if "\\begin{tabular}" in l:
            in_tab, first = True, True
            out.append(l)
            continue
        if "\\end{tabular}" in l:
            in_tab = False
            if out and out[-1].strip() == "\\midrule":
                out[-1] = "\\bottomrule"
            out.append(l)
            continue
        if in_tab and l.strip() in ("\\hline", "\\hline\\hline"):
            out.append("\\toprule" if first else "\\midrule")
            first = False
            continue
        out.append(l)
    return "\n".join(out)


SHORT_CAPTIONS = {
    'head_to_head.tex': '\\model{} against its backbone \\base{} on the six datasets (seed means; $\\Delta$ is \\model{} minus \\base{}; call by the half-range rule).',
    'baselines.tex': 'The two proposed models against three published lightweight networks trained from scratch under the identical protocol (mean$\\pm$std over five seeds).',
    'summary_auc.tex': 'Ablation: test AUC of every configuration on every dataset (mean$\\pm$std over five seeds; column names omit the MNIST suffix; bold: best configuration on the dataset), with parameters at two classes and multiply--accumulates per $224\\times224$ image. Groups as in Supplementary Table~\\ref{S-tab:models}.',
}
TABLE_NOTES = {}


def _replace_caption(text, cap, note=None):
    """Swap the generated (long) caption for the short main-text caption; the long one is kept in
    the docstring of the table function for the record."""
    i = text.find("\\caption{")
    if i < 0:
        return text
    j = i + len("\\caption{")
    depth = 1
    while depth and j < len(text):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    new = "\\caption{" + cap + "}"
    if note:
        new = note + "\n" + new
    return text[:i] + new + text[j:]


def write(fname, lines):
    text = _booktabs("\n".join(lines))
    if fname in SHORT_CAPTIONS:
        text = _replace_caption(text, SHORT_CAPTIONS[fname], TABLE_NOTES.get(fname))
    text = caption_on_top(text)          # journal style: captions above tables
    open(os.path.join(TAB, fname), "w").write(text + "\n")


def signed(v, d=3):
    """Signed fixed-point that never prints -0.000."""
    r = round(v, d)
    return f"{0.0:.{d}f}" if r == 0 else f"{r:+.{d}f}"


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fpb(p):
    return f"\\textbf{{{fp(p)}}}" if p < 0.05 else fp(p)


def ft(p):
    return "\\checkmark" if p < 0.05 else "--"


def results_table(ds, names):
    runs = ALL[ds]
    r0 = next(iter(runs.values()))[0]
    n_cls, n_test = r0["n_cls"], len(r0["y_test"])
    check_classes(ds, runs, names)
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\renewcommand{\\arraystretch}{1.25}",
         "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{|l|r|c|ccccc|}", "\\hline",
         "\\textbf{Model} & \\textbf{Params} & \\textbf{Seeds} & \\textbf{AUC} & \\textbf{AUPRC} & \\textbf{Bal.\\ Brier} $\\downarrow$ & \\textbf{Bal.\\ acc.\\ @$\\tau{=}0$} & \\textbf{Bal.\\ acc.\\ @$\\tau$} \\\\",
         "\\hline\\hline"]
    for i, (m, disp, *_) in enumerate(MODELS):
        if m not in runs:
            continue
        rs = runs[m]
        L.append(f"{'\\textbf{' + disp + '}' if m in PROPOSED else disp} & {params_for(m, n_cls):,} & {len(rs)} & {ms([r['auc'] for r in rs])} & {ms([r['auprc'] for r in rs])} & {ms([r['bbrier'] for r in rs])} & {ms([r['bacc0'] for r in rs], 2)} & {ms([r['bacct'] for r in rs], 2)} \\\\")
        if m in ("conv_base", "latefold_d", "conv_lattice2"):
            L.append("\\hline")
    if L[-1] != "\\hline":
        L.append("\\hline")
    aucw = "binary" if n_cls == 2 else "macro one-vs-rest"
    aprw = (f"average precision with the minority class ({names[0]}) as positive"
            if n_cls == 2 else "macro average precision")
    L += ["\\end{tabular}}%",
          f"\\caption{{{DSN[ds]}, test split ($n={n_test:,}$), {n_cls} classes. Mean$\\pm$std over the seeds present. AUC is {aucw}; AUPRC is {aprw}; lower balanced Brier is better; balanced accuracy in points at the plain argmax and after logit adjustment with $\\tau$ tuned on validation. The proposed pair is in bold; rows are grouped as reference, earlier ladder, conv\\_base + lattice variants, diagnostics.}}",
          f"\\label{{tab:results_{ds}}}", "\\end{table*}"]
    write(f"results_{ds}.tex", L)


def signature_table(ds):
    runs = ALL[ds]
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\renewcommand{\\arraystretch}{1.2}",
         "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{|l|cccc|}", "\\hline",
         "\\textbf{Model} & \\textbf{Final train loss} & \\textbf{Best-val epoch} & \\textbf{Val AUC} & \\textbf{Val $-$ test AUC} \\\\", "\\hline\\hline"]
    for m, disp, *_ in MODELS:
        if m not in runs:
            continue
        rs = runs[m]
        eps = [int(r["best_ep"]) for r in rs if not math.isnan(r["best_ep"])]
        L.append(f"{disp} & {ms([r['train_loss'] for r in rs])} & {min(eps)}--{max(eps)} & {ms([r['val_auc'] for r in rs])} & {ms([r['val_auc'] - r['auc'] for r in rs])} \\\\")
    L += ["\\hline", "\\end{tabular}}%",
          f"\\caption{{{DSN[ds]}, training signature: final-epoch training loss (asymmetric loss, $\\varepsilon=0.1$), range of the best-validation epoch of the tested checkpoint (0-indexed, of 60), validation AUC of that checkpoint and the validation-to-test AUC drop. Mean$\\pm$std over seeds.}}",
          f"\\label{{tab:signature_{ds}}}", "\\end{table}"]
    write(f"signature_{ds}.tex", L)


def recall_table(ds, names):
    runs = ALL[ds]
    freq = check_classes(ds, runs, names)
    short = [n.split(" / ")[0] if len(names) > 7 else n for n in names]
    L = ["\\begin{table*}[p]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}", "\\renewcommand{\\arraystretch}{1.15}",
         "\\resizebox{\\linewidth}{!}{%", f"\\begin{{tabular}}{{|l|{'c' * len(names)}|}}", "\\hline",
         "\\textbf{Model} & " + " & ".join(f"\\textbf{{{i}: {n}}}" for i, n in enumerate(short)) + " \\\\",
         "\\textit{test freq.} & " + " & ".join(f"{f:.3f}" for f in freq) + " \\\\", "\\hline\\hline"]
    for m, disp, *_ in MODELS:
        if m not in runs:
            continue
        rec = np.nanmean(np.array([r["recall"] for r in runs[m]], dtype=float), axis=0)
        L.append(f"{disp} & " + " & ".join(f"{v:.2f}" for v in rec) + " \\\\")
    L += ["\\hline", "\\end{tabular}}%",
          f"\\caption{{{DSN[ds]}, per-class recall at the validation-tuned $\\tau$, mean over seeds. Class indices follow the alphabetical class-folder order of torchvision \\texttt{{ImageFolder}}; the second header row gives each class's test-split frequency.}}",
          f"\\label{{tab:recall_{ds}}}", "\\end{table*}"]
    write(f"recall_{ds}.tex", L)


def perclass_auc_table(ds, names):
    runs = ALL[ds]
    if not all(k in runs for k in PROPOSED):
        return
    freq = check_classes(ds, runs, names)
    base = np.nanmean([r["cls_auc"] for r in runs[PROPOSED[0]]], axis=0)
    prop = np.nanmean([r["cls_auc"] for r in runs[PROPOSED[1]]], axis=0)
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\renewcommand{\\arraystretch}{1.2}",
         "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{|l|r|cc|r|}", "\\hline",
         "\\textbf{Class} & \\textbf{Test freq.} & \\textbf{conv\\_base} & \\textbf{conv\\_lattice} & $\\boldsymbol{\\Delta}$ \\\\", "\\hline\\hline"]
    for i, n in enumerate(names):
        L.append(f"{i}: {n} & {freq[i]:.3f} & {base[i]:.3f} & {prop[i]:.3f} & {prop[i] - base[i]:+.3f} \\\\")
    L += ["\\hline", "\\end{tabular}}%",
          f"\\caption{{{DSN[ds]}, per-class one-vs-rest AUC (mean over seeds) of the two proposed models. $\\Delta$ is conv\\_lattice minus conv\\_base.}}",
          f"\\label{{tab:perclass_auc_{ds}}}", "\\end{table}"]
    write(f"perclass_auc_{ds}.tex", L)
    return freq, base, prop


def seeds_table(ds):
    runs = ALL[ds]
    L = ["\\begin{table*}[p]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}", "\\renewcommand{\\arraystretch}{1.05}",
         "\\resizebox{\\linewidth}{!}{%",
         "\\begin{tabular}{|l|c|ccccc|c|cc|}", "\\hline",
         "\\textbf{Model} & \\textbf{Seed} & \\textbf{AUC} & \\textbf{AUPRC} & \\textbf{Bal.\\ Brier} & \\textbf{Bal.\\ acc.\\ @0} & \\textbf{Bal.\\ acc.\\ @$\\tau$} & $\\boldsymbol{\\tau}$ & \\textbf{Train loss} & \\textbf{Best ep.} \\\\", "\\hline\\hline"]
    for m, disp, *_ in MODELS:
        if m not in runs:
            continue
        for r in runs[m]:
            L.append(f"{disp} & {r['seed']} & {r['auc']:.4f} & {r['auprc']:.4f} & {r['bbrier']:.4f} & {r['bacc0']:.2f} & {r['bacct']:.2f} & {r['tau']:.2f} & {r['train_loss']:.3f} & {int(r['best_ep'])} \\\\")
        L.append("\\hline")
    L += ["\\end{tabular}}%",
          f"\\caption{{{DSN[ds]}, every run. $\\tau$ is the logit-adjustment strength tuned on validation (grid $[0,{TAU_MAX:g}]$, step $0.05$); balanced accuracy in points.}}",
          f"\\label{{tab:seeds_{ds}}}", "\\end{table*}"]
    write(f"seeds_{ds}.tex", L)


def summary_table():
    """Every configuration on every dataset (test AUC) with its parameter and MAC counts, so the
    ablation and its cost read from one table. MACs from paper/model_macs.json, written by
    src/inspect/lattice_costs.py."""
    keys = [d[0] for d in DATASETS]
    macs = json.load(open(os.path.join(REPO, "paper", "model_macs.json")))
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\renewcommand{\\arraystretch}{1.25}",
         "\\resizebox{\\linewidth}{!}{%", f"\\begin{{tabular}}{{|l|rr|{'c' * len(keys)}|}}", "\\hline",
         "\\textbf{Model} & \\textbf{Params} & \\textbf{MACs} & " + " & ".join(f"\\textbf{{{DSN[k].replace('MNIST', '')}}}" for k in keys) + " \\\\", "\\hline\\hline"]
    for m, disp, p2, *_ in MODELS:
        assert macs[m]["params2"] == p2, f"{m}: pinned {p2:,} params, counted {macs[m]['params2']:,}"
        cells = [f"{macs[m]['macs'] / 1e6:.1f}M"]
        for ds in keys:
            runs = ALL.get(ds)
            if runs is None:
                cells.append("pending")
            elif m not in runs:
                cells.append("--")
            else:
                c = ms([r["auc"] for r in runs[m]])
                best = max(round(mean(r["auc"] for r in rs), 3) for rs in runs.values() if rs[0]["model"] in MN)
                cells.append(f"\\textbf{{{c}}}" if round(mean(r["auc"] for r in runs[m]), 3) == best else c)
        L.append(f"{'\\textbf{' + disp + '}' if m in PROPOSED else disp} & {p2:,} & " + " & ".join(cells) + " \\\\")
        if m in ("conv_base", "latefold_d", "conv_lattice2"):
            L.append("\\hline")
    L += ["\\end{tabular}}%",
          "\\caption{Test AUC of every configuration on every dataset, mean$\\pm$std over five seeds; column names omit the MNIST suffix. Parameter counts are at two classes.}",
          "\\label{tab:summary_auc}", "\\end{table*}"]
    write("summary_auc.tex", L)


def head_to_head_table():
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\renewcommand{\\arraystretch}{1.25}",
         "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{|l|c|cc|rrrr|l|}", "\\hline",
         "\\textbf{Dataset} & \\textbf{Seeds} & \\textbf{conv\\_base AUC} & \\textbf{conv\\_lattice AUC} & $\\boldsymbol{\\Delta}$\\textbf{AUC} & $\\boldsymbol{\\Delta}$\\textbf{AUPRC} & $\\boldsymbol{\\Delta}$\\textbf{Bal.\\ Brier} & $\\boldsymbol{\\Delta}$\\textbf{Bal.\\ acc.\\ @$\\tau$} & \\textbf{Call} \\\\", "\\hline\\hline"]
    for ds, *_ in DATASETS:
        runs = ALL.get(ds)
        if runs is None or not all(k in runs for k in PROPOSED):
            L.append(f"{DSN[ds]} & pending & & & & & & & \\\\")
            continue
        a, b = runs[PROPOSED[0]], runs[PROPOSED[1]]
        v, gap = verdict(a, b)
        L.append(f"{DSN[ds]} & {len(a)}/{len(b)} & {ms([r['auc'] for r in a])} & {ms([r['auc'] for r in b])} & {gap:+.3f} & "
                 f"{mean(r['auprc'] for r in b) - mean(r['auprc'] for r in a):+.3f} & {mean(r['bbrier'] for r in b) - mean(r['bbrier'] for r in a):+.3f} & "
                 f"{mean(r['bacct'] for r in b) - mean(r['bacct'] for r in a):+.2f} & {v} \\\\")
    L += ["\\hline", "\\end{tabular}}%",
          "\\caption{The two proposed models head to head. $\\Delta$ is conv\\_lattice minus conv\\_base (seed means; balanced accuracy in points). The call is the mechanical heuristic of the study: win/loss only if $|\\Delta\\text{AUC}|$ exceeds the sum of the two models' half-ranges (max $-$ min over seeds, halved), otherwise tie. It is a heuristic, not a test; the paired tests are in Supplementary Table~\\ref{S-tab:paired_tests}.}",
          "\\label{tab:head_to_head}", "\\end{table*}"]
    write("head_to_head.tex", L)


def ladder_table():
    keys = [d[0] for d in DATASETS]
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}", "\\renewcommand{\\arraystretch}{1.25}",
         "\\resizebox{\\linewidth}{!}{%", f"\\begin{{tabular}}{{|l|r|l|{'c' * len(keys)}|}}", "\\hline",
         "\\textbf{Model} & \\textbf{Params} & \\textbf{Change} & " + " & ".join(f"\\textbf{{{DSN[k]}}}" for k in keys) + " \\\\", "\\hline\\hline"]
    for m, disp, p2, _, what in MODELS:
        cells = []
        for ds in keys:
            runs = ALL.get(ds)
            cells.append("pending" if runs is None else ("--" if m not in runs else ms([r["auc"] for r in runs[m]])))
        L.append(f"{disp} & {p2:,} & {what} & " + " & ".join(cells) + " \\\\")
        if m in ("conv_base", "latefold_d", "conv_lattice2"):
            L.append("\\hline")
    L += ["\\end{tabular}}%",
          "\\caption{The ablation ladder, test AUC (mean$\\pm$std over seeds). Each row states the one thing it changes relative to the model it is built from; parameter counts are at two classes. Rows 2--7 are the earlier ladder that replaced the dense stage; rows 8--10 keep conv\\_base intact and add the lattice stage; the last three rows are the normalisation/activation diagnostics.}",
          "\\label{tab:ladder}", "\\end{table*}"]
    write("ablation_ladder.tex", L)


def rungs_table():
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\renewcommand{\\arraystretch}{1.25}",
         "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{|l|rrr|r|}", "\\hline",
         "\\textbf{Dataset} & \\textbf{Rung 1} & \\textbf{Rung 2} & \\textbf{Norm/act.} & \\textbf{Lattice added} \\\\",
         " & latelocal $-$ conv\\_base & latefold\\_ds $-$ latelocal & latelocal\\_bn $-$ latelocal & conv\\_lattice $-$ conv\\_base \\\\", "\\hline\\hline"]
    RUNGS = []
    for ds in PRESENT:
        runs = ALL[ds]

        def dlt(a, b):
            if a in runs and b in runs:
                return mean(r["auc"] for r in runs[a]) - mean(r["auc"] for r in runs[b])
            return float("nan")
        row = (dlt("latelocal", "conv_base"), dlt("latefold_ds", "latelocal"), dlt("latelocal_bn", "latelocal"), dlt("conv_lattice", "conv_base"))
        RUNGS.append((ds, row))
        L.append(f"{DSN[ds]} & " + " & ".join(signed(v) for v in row) + " \\\\")
    L += ["\\hline", "\\end{tabular}}%",
          "\\caption{Decomposition of the ladder into its rungs, as differences of seed-mean test AUC. Rung 1 replaces the dense $64{\\to}80$ BatchNorm/ReLU stage by two depthwise-separable GroupNorm/Hardswish blocks; rung 2 swaps their $3\\times3$ spatial kernel for the $7\\times7$ dilation-4 lattice kernel with everything else fixed; the norm/activation column puts BatchNorm/ReLU back into the separable blocks at identical parameter count; the last column adds one lattice stage to the intact conv\\_base. Paired tests on the same contrasts are in Table~\\ref{tab:paired_tests}.}",
          "\\label{tab:rungs}", "\\end{table}"]
    write("rungs.tex", L)
    return RUNGS


def variants_table():
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\renewcommand{\\arraystretch}{1.25}",
         "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{|l|l|cccc|}", "\\hline",
         "\\textbf{Dataset} & \\textbf{Model} & \\textbf{AUC} & \\textbf{Bal.\\ Brier} $\\downarrow$ & \\textbf{Final train loss} & \\textbf{Val $-$ test AUC} \\\\", "\\hline\\hline"]
    for ds in PRESENT:
        runs = ALL[ds]
        ms_ = [m for m in ("conv_lattice", "conv_lattice_pre", "conv_lattice2") if m in runs]
        L.append(f"\\multirow{{{len(ms_)}}}{{*}}{{\\textbf{{{DSN[ds]}}}}}")
        for i, m in enumerate(ms_):
            rs = runs[m]
            L.append(f"{'' if i == 0 else ' '} & {MN[m]} & {ms([r['auc'] for r in rs])} & {ms([r['bbrier'] for r in rs])} & {ms([r['train_loss'] for r in rs])} & {ms([r['val_auc'] - r['auc'] for r in rs])} \\\\")
        L.append("\\hline")
    L += ["\\end{tabular}}%",
          "\\caption{Placement and count of the lattice stage on the intact conv\\_base: one stage at 80 channels after the dense stage (conv\\_lattice, 96,858 parameters), one stage at 64 channels before it (conv\\_lattice\\_pre, 93,530) and two stages after it (conv\\_lattice2, 108,378). Mean$\\pm$std over seeds.}",
          "\\label{tab:variants}", "\\end{table*}"]
    write("variants.tex", L)


def position_capacity_table():
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\renewcommand{\\arraystretch}{1.25}",
         "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{|l|ccc|ccc|cc|}", "\\hline",
         " & \\multicolumn{3}{c|}{\\textbf{AUC}} & \\multicolumn{3}{c|}{\\textbf{Final train loss}} & \\multicolumn{2}{c|}{\\textbf{Bal.\\ Brier}} \\\\",
         "\\textbf{Dataset} & dp (80k) & c (135k) & d (135k) & ds (55k) & dp (80k) & c (135k) & dp & c \\\\", "\\hline\\hline"]
    for ds in PRESENT:
        runs = ALL[ds]

        def c(m, k):
            return ms([r[k] for r in runs[m]]) if m in runs else "--"
        L.append(f"{DSN[ds]} & {c('latefold_dp', 'auc')} & {c('latefold_c', 'auc')} & {c('latefold_d', 'auc')} & {c('latefold_ds', 'train_loss')} & {c('latefold_dp', 'train_loss')} & {c('latefold_c', 'train_loss')} & {c('latefold_dp', 'bbrier')} & {c('latefold_c', 'bbrier')} \\\\")
    L += ["\\hline", "\\end{tabular}}%",
          "\\caption{Position against capacity. latefold\\_dp (80,026 parameters) adds only a per-(feature, cell) scale and shift to the fully shared latefold\\_ds (55,450); latefold\\_c and latefold\\_d (135,322) add a separate $3\\times3$ kernel and a separate affine per cell, with circulant and zero-padded lattice kernels respectively. Mean$\\pm$std over seeds.}",
          "\\label{tab:position_capacity}", "\\end{table*}"]
    write("position_capacity.tex", L)


def padding_table():
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\renewcommand{\\arraystretch}{1.25}",
         "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{|l|cc|r|l|}", "\\hline",
         "\\textbf{Dataset} & \\textbf{Zero-pad (ds)} & \\textbf{Circulant (cs)} & $\\boldsymbol{\\Delta}$\\textbf{AUC} & \\textbf{Call} \\\\", "\\hline\\hline"]
    for ds in PRESENT:
        runs = ALL[ds]
        if not all(k in runs for k in ("latefold_ds", "latefold_cs")):
            continue
        v, gap = verdict(runs["latefold_cs"], runs["latefold_ds"])
        L.append(f"{DSN[ds]} & {ms([r['auc'] for r in runs['latefold_ds']])} & {ms([r['auc'] for r in runs['latefold_cs']])} & {gap:+.3f} & {v} \\\\")
    L += ["\\hline", "\\end{tabular}}%",
          "\\caption{Zero padding against wraparound: latefold\\_ds and latefold\\_cs differ only in whether the $7\\times7$ dilation-4 kernel zero-pads or wraps at the border of the $28\\times28$ map (same parameter count, 55,450). $\\Delta$ is zero-pad minus circulant; the call is the half-range heuristic of main-text Table~\\ref{M-tab:head_to_head}.}",
          "\\label{tab:padding}", "\\end{table}"]
    write("padding.tex", L)


def backbone_normact_table():
    """The backbone's normalisation and activation, tested as latelocal_bn tests the
    stage's: conv_base / conv_lattice against their GroupNorm(1)+GELU twins, and the
    stage's own paired gain under the swapped backbone (conv_lattice_ln - conv_base_ln)."""
    need = ("conv_base", "conv_base_ln", "conv_lattice", "conv_lattice_ln")
    rows = []
    for ds in PRESENT:
        runs = ALL[ds]
        if not all(k in runs for k in need):
            continue
        vb, gb = verdict(runs["conv_base"], runs["conv_base_ln"])
        vl, gl = verdict(runs["conv_lattice"], runs["conv_lattice_ln"])
        _, gs = verdict(runs["conv_base_ln"], runs["conv_lattice_ln"])
        a = {r["seed"]: r["auc"] for r in runs["conv_base_ln"]}; b = {r["seed"]: r["auc"] for r in runs["conv_lattice_ln"]}
        up = sum(1 for k in a if k in b and b[k] > a[k]); n = sum(1 for k in a if k in b)
        rows.append(f"{DSN[ds]} & {ms([r['auc'] for r in runs['conv_base']])} & {ms([r['auc'] for r in runs['conv_base_ln']])} & {gb:+.3f} & {vb} & "
                    f"{ms([r['auc'] for r in runs['conv_lattice']])} & {ms([r['auc'] for r in runs['conv_lattice_ln']])} & {gl:+.3f} & {vl} & {gs:+.3f} ({up}/{n}) \\\\")
    if not rows:
        return False
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}", "\\renewcommand{\\arraystretch}{1.25}",
         "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{|l|cc r l|cc r l|c|}", "\\hline",
         " & \\multicolumn{4}{c|}{\\textbf{backbone alone}} & \\multicolumn{4}{c|}{\\textbf{backbone + lattice stage}} & \\textbf{stage under GN/GELU} \\\\",
         "\\textbf{Dataset} & \\textbf{BN+ReLU} & \\textbf{GN(1)+GELU} & $\\boldsymbol{\\Delta}$ & \\textbf{Call} & \\textbf{BN+ReLU} & \\textbf{GN(1)+GELU} & $\\boldsymbol{\\Delta}$ & \\textbf{Call} & $\\boldsymbol{\\Delta}$\\textbf{AUC} (seeds up) \\\\",
         "\\hline\\hline"] + rows + ["\\hline", "\\end{tabular}}%",
         "\\caption{Normalisation and activation in the backbone. conv\\_base\\_ln and conv\\_lattice\\_ln are conv\\_base and conv\\_lattice with GroupNorm(1) and GELU in place of BatchNorm and ReLU in the four dense stages, at identical parameter counts; the lattice stage is unchanged. Test AUC, mean$\\pm$std over five seeds; $\\Delta$ is GN(1)+GELU minus BN+ReLU (seed means) and the call is the study's half-range heuristic. The last column is the stage's own paired gain when both networks use GN(1)+GELU, conv\\_lattice\\_ln minus conv\\_base\\_ln, with the number of the five matched seeds on which it is positive.}",
         "\\label{tab:backbone_normact}", "\\end{table*}"]
    write("backbone_normact.tex", L)
    return True


def tests_table():
    L = ["\\begin{sidewaystable*}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}", "\\renewcommand{\\arraystretch}{1.12}",
         "\\resizebox{\\linewidth}{!}{%",
         "\\begin{tabular}{ll|rrrrrr|rrrrrr}", "\\toprule",
         " & & \\multicolumn{6}{c|}{\\textbf{AUC}} & \\multicolumn{6}{c}{\\textbf{Balanced accuracy @$\\tau$ (pp)}} \\\\",
         "\\textbf{Family} & \\textbf{Contrast} & $\\Delta$ & $n$ & $p$ & $p_{\\text{H}}$ & $r$ & TOST & $\\Delta$ & $n$ & $p$ & $p_{\\text{H}}$ & $r$ & TOST \\\\", "\\midrule"]
    seen = []
    for t in TESTS:
        if (t["family"], t["contrast"]) not in seen:
            seen.append((t["family"], t["contrast"]))
    prev = None
    for fam, con in seen:
        ta = next(t for t in TESTS if t["family"] == fam and t["contrast"] == con and t["metric"] == "auc")
        tb = next(t for t in TESTS if t["family"] == fam and t["contrast"] == con and t["metric"] == "bacct")
        if prev is not None and fam != prev:
            L.append("\\midrule")
        prev = fam
        L.append(f"{fam} & {con} & {ta['delta']:+.4f} & {ta['n']} & {fp(ta['p'])} & {fpb(ta['ph'])} & {ta['r']:+.2f} & {ft(ta['tost'])} & {tb['delta']:+.2f} & {tb['n']} & {fp(tb['p'])} & {fpb(tb['ph'])} & {tb['r']:+.2f} & {ft(tb['tost'])} \\\\")
    L += ["\\midrule", " & & \\multicolumn{6}{c|}{\\textbf{AUPRC}} & \\multicolumn{6}{c}{\\textbf{Balanced Brier} ($\\downarrow$)} \\\\", "\\midrule"]
    prev = None
    for fam, con in seen:
        ta = next(t for t in TESTS if t["family"] == fam and t["contrast"] == con and t["metric"] == "auprc")
        tb = next(t for t in TESTS if t["family"] == fam and t["contrast"] == con and t["metric"] == "bbrier")
        if prev is not None and fam != prev:
            L.append("\\midrule")
        prev = fam
        L.append(f"{fam} & {con} & {ta['delta']:+.4f} & {ta['n']} & {fp(ta['p'])} & {fpb(ta['ph'])} & {ta['r']:+.2f} & {ft(ta['tost'])} & {tb['delta']:+.4f} & {tb['n']} & {fp(tb['p'])} & {fpb(tb['ph'])} & {tb['r']:+.2f} & {ft(tb['tost'])} \\\\")
    dsl = ", ".join(DSN[d] for d in PRESENT)
    L += ["\\bottomrule", "\\end{tabular}}%",
          f"\\caption{{Paired two-sided Wilcoxon signed-rank tests on runs matched on dataset and seed, pooled over the datasets present ({dsl}). $\\Delta$ is the mean paired difference (first model minus second), $r$ the matched-pairs rank-biserial correlation, $p_{{\\text{{H}}}}$ the Holm--Bonferroni-corrected value within each contrast over its four metrics ({len(TESTS)} tests in all), bold where it survives at $\\alpha=0.05$. TOST marks contrasts positively established as equivalent within $\\pm0.01$ AUC, AUPRC or balanced Brier, or $\\pm1$ point of balanced accuracy. Exact null distribution for $n\\leq30$.}}",
          "\\label{tab:paired_tests}", "\\end{sidewaystable*}"]
    write("paired_tests.tex", L)


def reference_table():
    """One table of published figures around the two proposed models, AUC / ACC per dataset:
    the MedMNIST v2 from-scratch benchmark, ImageNet-pretrained networks fine-tuned at 224,
    recent lightweight medical classifiers, and this work. Protocols differ in every group,
    so the caption says no difference is computed; the table exists so the two proposed
    models can be read against every number a reviewer might quote, on one page."""
    keys = [d[0] for d in DATASETS]
    ncol = len(keys) + 4

    def cell(v, pct):
        if v is None:
            return "--"
        auc, acc = v
        f = (lambda x: "--" if x is None else f"{(x / 100 if pct else x):.3f}")
        return f"{f(auc)} / {f(acc)}"

    def group(title):
        return ["\\hline", f"\\multicolumn{{{ncol}}}{{|l|}}{{\\emph{{{title}}}}} \\\\", "\\hline"]

    L = ["\\begin{sidewaystable*}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}", "\\renewcommand{\\arraystretch}{1.2}",
         "\\resizebox{\\linewidth}{!}{%", f"\\begin{{tabular}}{{|l r l c|{'c' * len(keys)}|}}", "\\hline",
         "\\textbf{Method} & \\textbf{Params} & \\textbf{Init.} & \\textbf{Seeds} & "
         + " & ".join(f"\\textbf{{{DSN[k].replace('MNIST', '')}}}" for k in keys) + " \\\\"]
    L += group("MedMNIST v2 benchmark, trained from scratch, $28$ or $224$ as marked")
    v2_params = {"ResNet-18": "11.2M", "ResNet-50": "$\\approx$23.5M"}
    for i, meth in enumerate(REFERENCE["methods"]):
        prm = next((v for k, v in v2_params.items() if meth.startswith(k)), "--")
        L.append(f"{meth} \\cite{{medmnistv2}} & {prm} & none & $\\geq$3 & "
                 + " & ".join(cell(REFERENCE[k][i], False) for k in keys) + " \\\\")
    L += group("ImageNet-scale pretraining, fine-tuned end-to-end at $224$")
    for grp, name, cite, prm, init, seeds, pct, vals in PUBLISHED:
        if grp == "pre":
            L.append(f"{name} \\cite{{{cite}}} & {prm} & {init} & {seeds} & " + " & ".join(cell(vals.get(k), pct) for k in keys) + " \\\\")
    L += group("Published lightweight medical classifiers at $224$")
    for grp, name, cite, prm, init, seeds, pct, vals in PUBLISHED:
        if grp == "light":
            L.append(f"{name} \\cite{{{cite}}} & {prm} & {init} & {seeds} & " + " & ".join(cell(vals.get(k), pct) for k in keys) + " \\\\")
    L += group("This work, trained from scratch at $224$ (main-text Section~\\ref{M-sec:protocol})")
    for m, disp in (("conv_base", "\\textbf{ConvBase} (\\texttt{conv\\_base})"),
                    ("conv_lattice", "\\textbf{ConvLatticeNet} (\\texttt{conv\\_lattice})")):
        cells = []
        for k in keys:
            rs = (ALL.get(k) or {}).get(m)
            cells.append("--" if not rs else f"{mean(r['auc'] for r in rs):.3f} / {mean(r['acc'] for r in rs):.3f}")
        L.append(f"{disp} & {params_for(m, 2):,} & none & 5 & " + " & ".join(cells) + " \\\\")
    L += ["\\hline", "\\end{tabular}}%",
          "\\caption{The two proposed models beside published results on the same six datasets; cells are AUC / accuracy, sources printing percentages divided by $100$. "
          "Every group follows its own protocol and none matches ours, so no difference is computed. "
          "MedMNIST v2 \\cite{medmnistv2}: cross-entropy, Adam, batch 128, 100 epochs, no augmentation, mean of at least three trials. "
          "MedMNIST+ \\cite{doerrich2025medmnistplus}: ImageNet-1k initialisation, AdamW, 100 epochs with early stopping, mean of three seeds (Supplementary Tables S1, S2, S4 and the per-dataset tables in the authors' repository). "
          "Wu and Papie\\.z \\cite{wu2025foundation}: end-to-end fine-tuning for 15,000 iterations, mean of three runs; parameter counts from their Appendix~A, also used for the MedMNIST+ rows. "
          "MedLiT \\cite{lee2026medlit}: Table~2, single run, as its authors state. MedNet \\cite{ferdous2025mednet}: Table~1, $224$ rows with CBAM, mean of three runs, initialisation not stated; two of our six datasets. "
          "MedSpectralNet \\cite{afrin2026medspectralnet}: Table~3, accuracy only, ImageNet-pretrained ResNet-18 backbone, training resolution and seeds not stated. "
          "The rows for this work are seed means; their accuracy is at the plain argmax to match the benchmarks' convention, not at the tuned operating point used elsewhere in the paper, and their standard deviations are in Table~\\ref{tab:ladder} and Section~\\ref{app:seeds}. Parameters at two classes.}",
          "\\label{tab:reference}", "\\end{sidewaystable*}"]
    write("reference.tex", L)
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\renewcommand{\\arraystretch}{1.25}",
         "\\begin{tabular}{|l|cc|}", "\\hline", "\\textbf{Dataset (plane)} & \\textbf{AUC} & \\textbf{ACC} \\\\", "\\hline\\hline"]
    for k, (a, c) in REFERENCE["organ_planes"].items():
        L.append(f"{k} & {a:.3f} & {c:.3f} \\\\")
    L += ["\\hline", "\\end{tabular}",
          "\\caption{The same eleven-organ task in three planes, ResNet-18 at 224, from \\cite{medmnistv2} Table~3. The sagittal plane used here is the hardest by a wide margin.}",
          "\\label{tab:organ_planes}", "\\end{table}"]
    write("organ_planes.tex", L)


def _baseline_params(model, n_cls):
    """Exact count from paper/baseline_params.json (written by
    src/models/baselines/check.py on a machine with torchvision); '--' if absent."""
    path = os.path.join(REPO, "paper", "baseline_params.json")
    try:
        v = json.load(open(path)).get(model, {}).get(str(n_cls))
    except FileNotFoundError:
        v = None
    return f"{v:,}" if isinstance(v, int) else "--"


def baselines_table():
    """Only written once at least one baseline run exists on some dataset.
    One block per dataset: the two proposed models first, then the baselines,
    so the comparison a reviewer wants is on one line of sight."""
    rows = []
    for ds in PRESENT:
        block = []
        for m in PROPOSED:
            if m in ALL[ds]:
                rs = ALL[ds][m]
                block.append(f"{DSN[ds]} & \\textbf{{{MN[m]}}} & {params_for(m, NC[ds]):,} & {len(rs)} & {ms([r['auc'] for r in rs])} & {ms([r['auprc'] for r in rs])} & {ms([r['bbrier'] for r in rs])} & {ms([r['bacct'] for r in rs], 2)} \\\\")
        for m, disp in BASELINES:
            if m in ALL[ds]:
                rs = ALL[ds][m]
                block.append(f"{DSN[ds]} & {disp} & {_baseline_params(m, NC[ds])} & {len(rs)} & {ms([r['auc'] for r in rs])} & {ms([r['auprc'] for r in rs])} & {ms([r['bbrier'] for r in rs])} & {ms([r['bacct'] for r in rs], 2)} \\\\")
        if any(m in ALL[ds] for m, _ in BASELINES):
            rows += block + ["\\hline"]
    if not rows:
        return False
    rows = rows[:-1]   # no doubled rule before the closing one
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\renewcommand{\\arraystretch}{1.25}",
         "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{|l|l|r|c|cccc|}", "\\hline",
         "\\textbf{Dataset} & \\textbf{Model} & \\textbf{Params} & \\textbf{Seeds} & \\textbf{AUC} & \\textbf{AUPRC} & \\textbf{Bal.\\ Brier} $\\downarrow$ & \\textbf{Bal.\\ acc.\\ @$\\tau$} \\\\", "\\hline\\hline"] + rows + [
         "\\hline", "\\end{tabular}}%",
         "\\caption{The two proposed models against three published lightweight baselines (torchvision reference implementations, randomly initialised, trained from scratch under the identical protocol: same configs, seeds, selection and operating-point rule). Parameter counts at each dataset's class count. Mean$\\pm$std over seeds.}",
         "\\label{tab:baselines}", "\\end{table*}"]
    write("baselines.tex", L)
    return True


def status_table():
    keys = [d[0] for d in DATASETS]
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}", "\\renewcommand{\\arraystretch}{1.15}",
         "\\resizebox{\\linewidth}{!}{%", f"\\begin{{tabular}}{{|l|{'c' * len(keys)}|}}", "\\hline",
         "\\textbf{Model} & " + " & ".join(f"\\textbf{{{DSN[k]}}}" for k in keys) + " \\\\", "\\hline\\hline"]
    for m, disp, *_ in MODELS + [(k, d, None, None, None) for k, d in BASELINES]:
        cells = []
        for ds in keys:
            runs = ALL.get(ds)
            if runs is None:
                cells.append("pending")
            else:
                found = sorted(r["seed"] for r in runs.get(m, []))
                miss = sorted(set(SEEDS) - set(found))
                cells.append(f"{len(found)}/5" + ("" if not miss else " (missing " + ", ".join(map(str, miss)) + ")"))
        L.append(f"{disp} & " + " & ".join(cells) + " \\\\")
    L += ["\\hline", "\\end{tabular}}%",
          "\\caption{Completed seeds per model and dataset.}",
          "\\label{tab:status}", "\\end{table}"]
    write("status.tex", L)


def macs_table():
    """Exact multiply-accumulate counts, from paper/model_macs.json, which
    src/models/patchnet/preflight.py's count_macs() writes on a machine with
    torch (see the header of that file). Absent -> no file, and the paper's
    \\pendingtable note stands."""
    path = os.path.join(REPO, "paper", "model_macs.json")
    if not os.path.exists(path):
        return False
    d = json.load(open(path))
    base = d.get("conv_base", {}).get("macs")
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}",
         "\\renewcommand{\\arraystretch}{1.25}", "\\begin{tabular}{|l|rrrr|}", "\\hline",
         "\\textbf{Model} & \\textbf{Params (2 cls)} & \\textbf{MACs} & \\textbf{FLOPs$^\\dagger$} & \\textbf{vs \\texttt{conv\\_base}} \\\\",
         "\\hline\\hline"]
    for m, disp, p2, *_ in MODELS:
        # The *_ln diagnostics only swap BatchNorm+ReLU for GroupNorm+GELU; the counting hooks
        # exclude normalisation and activation, so their MACs are those of the model they modify.
        src = m if m in d else (m[:-3] if m.endswith("_ln") and m[:-3] in d else None)
        if src is None:
            continue
        macs, pr = d[src]["macs"], (d[m]["params2"] if m in d else p2)
        L.append(f"{disp} & {pr:,} & {macs / 1e6:.1f}M & {2 * macs / 1e6:.1f}M & {macs / base:.2f}$\\times$ \\\\")
    extra = [("conv_base_wide", "conv\\_base\\_wide"), ("conv_lattice_k7_d1", "conv\\_lattice\\_k7\\_d1"),
             ("conv_lattice_k7_d2", "conv\\_lattice\\_k7\\_d2"), ("conv_lattice_k3_d4", "conv\\_lattice\\_k3\\_d4"),
             ("conv_lattice_k5_d4", "conv\\_lattice\\_k5\\_d4"), ("conv_lattice_56", "conv\\_lattice\\_56")]
    if any(m in d for m, _ in extra):
        L.append("\\hline")
        for m, disp in extra:
            if m in d:
                L.append(f"{disp} & {d[m]['params2']:,} & {d[m]['macs'] / 1e6:.1f}M & {2 * d[m]['macs'] / 1e6:.1f}M & {d[m]['macs'] / base:.2f}$\\times$ \\\\")
    if any(m in d for m, _ in BASELINES):
        L.append("\\hline")
        for m, disp in BASELINES:
            if m in d:
                macs, pr = d[m]["macs"], d[m]["params2"]
                L.append(f"{disp} & {pr:,} & {macs / 1e6:.1f}M & {2 * macs / 1e6:.1f}M & {macs / base:.2f}$\\times$ \\\\")
    L += ["\\hline", "\\end{tabular}",
          "\\caption{Parameters at two classes and operation counts for one "
          "$224\\times224$ image. MAC totals follow the model-counting hooks; $^\\dagger$FLOPs are the "
          "conventional $2\\times$MAC estimate and exclude normalization, activation, pooling comparisons "
          f"and residual additions. The lattice stage adds ${100 * (d['conv_lattice']['macs'] / base - 1):.1f}\\%$ to the "
          f"MACs of \\texttt{{conv\\_base}} and ${100 * (d['conv_lattice']['params2'] / d['conv_base']['params2'] - 1):.1f}\\%$ to its parameters. "
          "The middle block holds the control models of main-text Section~\\ref{M-sec:controls}. Models that replace "
          "the dense $64{\\to}80$ stage rather than following it are cheaper than the reference "
          "on both counts.}",
          "\\label{tab:macs}", "\\end{table}"]
    write("macs.tex", L)
    return True


# ------------------------------------------------------------------ figures ---

# ----------------------------------------------------------------- figures ---
# One colour per entity, fixed across every figure: the proposed model is blue, its
# backbone orange, the three published baselines aqua / yellow / magenta, the two
# intact-backbone variants green / violet, latefold_ds (the shared configuration the
# text compares head-to-head with the proposed model) red, the rest of the replaced-
# layer ladder greys with distinct markers. The hues are the CVD-validated categorical
# order used throughout; grey marks the tier the paper treats as context.
COLORS = ("\\definecolor{vizblue}{HTML}{2a78d6}\\definecolor{vizorange}{HTML}{eb6834}\\definecolor{vizaqua}{HTML}{1baf7a}"
          "\\definecolor{vizyellow}{HTML}{eda100}\\definecolor{vizmagenta}{HTML}{e87ba4}\\definecolor{vizgreen}{HTML}{008300}"
          "\\definecolor{vizviolet}{HTML}{4a3aa7}\\definecolor{vizred}{HTML}{e34948}"
          "\\definecolor{vizgrey}{HTML}{52514e}\\definecolor{vizgrey2}{HTML}{8a8987}\\definecolor{vizgrey3}{HTML}{b5b3ad}")
STYLE = ("ymajorgrids, grid style={gray!20}, axis line style={gray!60}, tick style={gray!60}, "
         "tick label style={font=\\footnotesize}, label style={font=\\footnotesize}, "
         "legend cell align=left, legend style={anchor=north, font=\\footnotesize, draw=none, "
         "/tikz/every even column/.append style={column sep=10pt}}, "
         "every axis plot/.append style={line width=1.1pt, mark size=2.4pt}")
# Training-split sizes as the paper states them (Section 4.3; OrganSMNIST as on disk).
TRAIN = {"derma": 7007, "breast": 546, "pneumonia": 4708, "organs": 13932, "retina": 1080, "blood": 11959}
SHORT = lambda ds: DSN[ds].replace("MNIST", "")


def _by_size():
    return sorted(PRESENT, key=lambda d: TRAIN[d])


def _logx_axis(order):
    """Shared x axis: training images on a log scale, dataset names in two alternating
    rows so that neighbours (Blood 11,959 / OrganS 13,932) never collide."""
    row1, row2 = order[0::2], order[1::2]
    ticks = lambda ds: ",".join(str(TRAIN[d]) for d in ds)
    labels = lambda ds: ",".join(f"{{{SHORT(d)}}}" for d in ds)
    return ("xmode=log, log basis x=10, xmin=380, xmax=24000, "
            f"xtick={{{ticks(row1)}}}, xticklabels={{{labels(row1)}}}, "
            f"extra x ticks={{{ticks(row2)}}}, extra x tick labels={{{labels(row2)}}}, "
            "extra x tick style={tick label style={yshift=-1.25em}, grid=none}, "
            "xlabel={training images (log scale)}, xlabel style={yshift=-1.1em}, "
            "yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}, scaled y ticks=false, "
            "width=\\linewidth, " + STYLE)


def _auc_series(m, order):
    pts = []
    for d in order:
        rs = ALL[d].get(m)
        if rs:
            pts.append(f"({TRAIN[d]},{mean(r['auc'] for r in rs):.4f}) +- (0,{sd(r['auc'] for r in rs):.4f})")
    return " ".join(pts)


def _delta_series(m, order):
    pts = []
    for d in order:
        a = {r["seed"]: r["auc"] for r in ALL[d].get("conv_base", [])}
        b = {r["seed"]: r["auc"] for r in ALL[d].get(m, [])}
        seeds = sorted(set(a) & set(b))
        if seeds:
            pts.append(f"({TRAIN[d]},{mean(b[k] - a[k] for k in seeds):+.4f})")
    return " ".join(pts)


def _plot(L, m, col, mark, extra, series, legend):
    L.append(f"\\addplot[{col}, mark={mark}, {extra + ', ' if extra else ''}mark options={{fill={col}}}] coordinates {{{series}}};")
    L.append(f"\\addlegendentry{{{legend}}}")


def fig_datasize():
    """assets/fig_datasize.tex: (a) test AUC of the two proposed models and the three
    published baselines against training images; (b) the two intact-backbone
    variants and the proposed model relative to the backbone, paired seed means.
    The replaced-layer ladder has its own figure (fig_ladder): ten lines on one
    axis were unreadable, and the two groups answer different questions."""
    order = _by_size()
    if len(order) < 2:
        return False
    ax = _logx_axis(order)
    L = ["% generated by src/inspect/make_lattice_tables.py -- do not edit", COLORS,
         "\\begin{subfigure}[b]{\\linewidth}\\centering", "\\begin{tikzpicture}",
         f"\\begin{{axis}}[{ax}, height=0.44\\linewidth, ylabel={{test AUC (mean $\\pm$ std over seeds)}}, enlarge y limits=0.08, "
         "legend pos=south east, legend style={font=\\scriptsize, draw=black!30}, legend columns=1, "
         "error bars/y dir=both, error bars/y explicit, error bars/error bar style={line width=0.6pt, gray!70}, error bars/error mark options={rotate=90, mark size=1.6pt, gray!70}]"]
    for m, disp, col, mark, extra in [("conv_lattice", "\\model{}", "vizblue", "*", "line width=1.5pt"), ("conv_base", "\\base{}", "vizorange", "square*", ""),
                                      ("shufflenet_v2_x05", "ShuffleNetV2 $\\times0.5$", "vizaqua", "triangle*", ""),
                                      ("squeezenet1_1", "SqueezeNet 1.1", "vizyellow", "diamond*", ""), ("mobilenetv3_small", "MobileNetV3-Small", "vizmagenta", "pentagon*", "")]:
        if any(m in ALL[d] for d in order):
            _plot(L, m, col, mark, extra, _auc_series(m, order), disp)
    L += ["\\end{axis}", "\\end{tikzpicture}", "\\caption{Proposed models and published baselines.}\\label{fig:datasize_a}", "\\end{subfigure}\\par\\medskip",
          "\\begin{subfigure}[b]{\\linewidth}\\centering", "\\begin{tikzpicture}",
          f"\\begin{{axis}}[{ax}, height=0.36\\linewidth, ylabel={{$\\Delta$ test AUC vs.\\ \\base{{}} (paired seed means)}}, enlarge y limits=0.15, "
          "legend pos=north west, legend style={font=\\scriptsize, draw=black!30}, legend columns=2]",
          "\\addplot[vizorange, dashed, line width=1pt, no markers] coordinates {(380,0) (24000,0)};", "\\addlegendentry{\\base{} (reference)}"]
    for m, col, mark, extra in [("conv_lattice", "vizblue", "*", "line width=1.5pt"), ("conv_lattice_pre", "vizgreen", "square*", ""), ("conv_lattice2", "vizviolet", "triangle*", "")]:
        if any(m in ALL[d] for d in order):
            _plot(L, m, col, mark, extra, _delta_series(m, order), f"\\texttt{{{MN[m]}}}")
    L += ["\\end{axis}", "\\end{tikzpicture}", "\\caption{Intact-backbone configurations relative to the backbone.}\\label{fig:datasize_b}", "\\end{subfigure}"]
    open(os.path.join(ASSETS, "fig_datasize.tex"), "w").write("\n".join(L) + "\n")
    return True


def fig_ladder():
    """assets/fig_ladder.tex: every configuration that replaces the dense 64->80 layer,
    relative to the backbone, on the data-size axis; the proposed model in blue for
    reference and latefold_ds (the head-to-head comparison of Section 5.8.1) in red."""
    order = _by_size()
    if len(order) < 2:
        return False
    L = ["% generated by src/inspect/make_lattice_tables.py -- do not edit", COLORS, "\\begin{tikzpicture}",
         f"\\begin{{axis}}[{_logx_axis(order)}, height=0.55\\linewidth, ylabel={{$\\Delta$ test AUC vs.\\ \\base{{}} (paired seed means)}}, enlarge y limits=0.1, "
         "legend style={at={(0.5,-0.30)}}, legend columns=3]",
         "\\addplot[vizorange, dashed, line width=1pt, no markers] coordinates {(380,0) (24000,0)};", "\\addlegendentry{\\base{} (reference)}"]
    for m, col, mark, extra in [("conv_lattice", "vizblue", "*", "line width=1.5pt"), ("latefold_ds", "vizred", "square*", "line width=1.3pt"),
                                ("latelocal", "vizgrey", "o", ""), ("latefold_cs", "vizgrey2", "triangle", ""), ("latefold_dp", "vizgrey", "diamond", "densely dashed"),
                                ("latefold_c", "vizgrey3", "pentagon", ""), ("latefold_d", "vizgrey2", "x", "densely dashed"), ("latelocal_bn", "vizgrey", "+", "dotted")]:
        if any(m in ALL[d] for d in order):
            _plot(L, m, col, mark, extra, _delta_series(m, order), "\\model{}" if m == "conv_lattice" else f"\\texttt{{{MN[m]}}}")
    L += ["\\end{axis}", "\\end{tikzpicture}"]
    open(os.path.join(ASSETS, "fig_ladder.tex"), "w").write("\n".join(L) + "\n")
    return True


def fig_rung_deltas(RUNGS):
    """Grouped bars per dataset (ordered by training images): the AUC change of rung 1,
    rung 2 and the added lattice stage. The ladder's two steps in greys, the proposed
    step in the proposed model's blue."""
    rows = dict(RUNGS)
    order = [d for d in _by_size() if d in rows]
    cats = ",".join(SHORT(d) for d in order)
    L = ["% generated by src/inspect/make_lattice_tables.py -- do not edit", COLORS, "\\begin{tikzpicture}",
         f"\\begin{{axis}}[ybar, bar width=9pt, width=\\linewidth, height=0.58\\linewidth, ylabel={{$\\Delta$ test AUC (seed means)}}, "
         f"symbolic x coords={{{cats}}}, xtick=data, enlarge x limits=0.12, enlarge y limits={{upper, value=0.15}}, "
         "xlabel={datasets ordered by training images}, "
         "legend style={at={(0.5,-0.22)}, legend columns=1}, area legend, "
         "yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}, scaled y ticks=false, " + STYLE + "]",
         f"\\draw[gray!60] (axis cs:{SHORT(order[0])},0) -- (axis cs:{SHORT(order[-1])},0);"]
    # NOTE: legend text must use \ensuremath, NOT $...$. pgfplots re-reads the
    # argument of \addlegendentry in a context where a literal $ raises
    # "Missing control sequence inserted"; \ensuremath{} is the portable form.
    for idx, name, col in [(0, "rung 1: dense stage \\ensuremath{\\to} separable blocks", "vizgrey3"),
                           (1, "rung 2: local \\ensuremath{3\\times3} \\ensuremath{\\to} lattice kernel", "vizgrey"),
                           (3, "lattice stage added to the intact backbone (\\model{})", "vizblue")]:
        pts = " ".join(f"({SHORT(d)},{rows[d][idx]:.4f})" for d in order if not math.isnan(rows[d][idx]))
        L.append(f"\\addplot[fill={col}, draw=none] coordinates {{{pts}}};")
        L.append(f"\\addlegendentry{{{name}}}")
    L += ["\\end{axis}", "\\end{tikzpicture}"]
    open(os.path.join(ASSETS, "fig_rung_deltas.tex"), "w").write("\n".join(L) + "\n")


def fig_perclass_derma(freq, base, prop, names):
    """Per-class one-vs-rest AUC gain on DermaMNIST. The class's share of the test split
    sits in the tick label, not on the bar, so nothing on the bar can be misread as
    its value."""
    short = ["AKIEC", "BCC", "BKL", "DF", "NV", "MEL", "VASC"]
    cats = ",".join(short)
    ticklabels = ",".join(f"{{{short[i]}\\\\{100 * freq[i]:.1f}\\%}}" for i in range(len(names)))
    L = ["% generated by src/inspect/make_lattice_tables.py -- do not edit", COLORS, "\\begin{tikzpicture}",
         f"\\begin{{axis}}[ybar, bar width=14pt, width=\\linewidth, height=0.55\\linewidth, ylabel={{$\\Delta$ one-vs-rest AUC, \\model{{}} $-$ \\base{{}}}}, "
         f"symbolic x coords={{{cats}}}, xtick=data, xticklabels={{{ticklabels}}}, x tick label style={{align=center}}, "
         "xlabel={class (share of the test split)}, enlarge x limits=0.1, ymin=0, enlarge y limits={upper, value=0.1}, "
         "yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}, scaled y ticks=false, " + STYLE + "]",
         "\\addplot[fill=vizblue, draw=none] coordinates {" + " ".join(f"({short[i]},{prop[i] - base[i]:.4f})" for i in range(len(names))) + "};",
         "\\end{axis}", "\\end{tikzpicture}"]
    open(os.path.join(ASSETS, "fig_perclass_derma.tex"), "w").write("\n".join(L) + "\n")


# --------------------------------------------------------------------- run ---

for ds, _, names in DATASETS:
    if ALL[ds] is None:
        continue
    results_table(ds, names)
    signature_table(ds)
    recall_table(ds, names)
    seeds_table(ds)
    pc = perclass_auc_table(ds, names) if len(names) > 2 else None
    if ds == "derma" and pc is not None:
        fig_perclass_derma(*pc, names)
summary_table()
head_to_head_table()
ladder_table()
RUNGS = rungs_table()
variants_table()
position_capacity_table()
padding_table()
backbone_normact_table()
tests_table()
reference_table()
status_table()
have_macs = macs_table()
have_baselines = baselines_table()
fig_datasize()
fig_ladder()
if RUNGS:
    fig_rung_deltas(RUNGS)

# ------------------------------------------------------------------ stats.md --
S = ["# Lattice ladder: numbers behind the paper", f"datasets present: {', '.join(PRESENT)}; runs: {len(R)}",
     f"baseline runs present: {have_baselines}", ""]
S.append("## Per dataset x model (test; mean±std [half-range] over seeds; bacc in pp)")
for ds in PRESENT:
    S.append(f"\n### {DSN[ds]}")
    for m, *_ in MODELS:
        rs = ALL[ds].get(m)
        if not rs:
            continue
        S.append(f"- {m:17s} n={len(rs)}  auc {mean(r['auc'] for r in rs):.4f}±{sd(r['auc'] for r in rs):.4f} [hr {hr(r['auc'] for r in rs):.4f}]  "
                 f"auprc {mean(r['auprc'] for r in rs):.4f}±{sd(r['auprc'] for r in rs):.4f}  bbrier {mean(r['bbrier'] for r in rs):.4f}±{sd(r['bbrier'] for r in rs):.4f}  "
                 f"bacc0 {mean(r['bacc0'] for r in rs):.2f}  bacct {mean(r['bacct'] for r in rs):.2f}±{sd(r['bacct'] for r in rs):.2f}  "
                 f"train_loss {mean(r['train_loss'] for r in rs):.3f}  best_ep {min(int(r['best_ep']) for r in rs)}-{max(int(r['best_ep']) for r in rs)}  "
                 f"val-test auc {mean(r['val_auc'] - r['auc'] for r in rs):.4f}")
S.append("\n## Head to head, conv_lattice vs conv_base (half-range heuristic)")
for ds in PRESENT:
    runs = ALL[ds]
    if all(k in runs for k in PROPOSED):
        a, b = runs[PROPOSED[0]], runs[PROPOSED[1]]
        v, gap = verdict(a, b)
        S.append(f"- {DSN[ds]}: dAUC {gap:+.4f} summed half-range {hr(r['auc'] for r in a) + hr(r['auc'] for r in b):.4f} -> {v}; "
                 f"dAUPRC {mean(r['auprc'] for r in b) - mean(r['auprc'] for r in a):+.4f}; dBrier {mean(r['bbrier'] for r in b) - mean(r['bbrier'] for r in a):+.4f}; "
                 f"dbacc@tau {mean(r['bacct'] for r in b) - mean(r['bacct'] for r in a):+.2f}pp; dbacc@0 {mean(r['bacc0'] for r in b) - mean(r['bacc0'] for r in a):+.2f}pp")
S.append("\n## Paired tests (Holm over the whole family)")
for t in TESTS:
    S.append(f"- [{t['family']}] {t['contrast']} | {t['metric']}: d={t['delta']:+.4f} (sd {t['sdd']:.4f}) n={t['n']} agree={t['agree']}/{t['n']} p={t['p']:.3g} pH={t['ph']:.3g} r={t['r']:+.2f} tost={t['tost']:.3f}")
S.append("\n## conv_lattice vs conv_base per dataset (exact Wilcoxon, n<=5: minimum attainable two-sided p is 0.0625; not in the Holm family)")
for x in PERDS:
    S.append(f"- {DSN[x['ds']]} {x['metric']}: d={x['delta']:+.4f} n={x['n']} p={x['p']:.3f} r={x['r']:+.2f} tost={x['tost']:.3f}")
S.append("\n## Rungs (dAUC of seed means): rung1, rung2, norm/act, lattice added")
for ds, row in RUNGS:
    S.append(f"- {DSN[ds]}: " + ", ".join(f"{v:+.4f}" for v in row))
S.append("\n## Test-set sizes and class frequencies read from the dumps")
for ds, _, names in DATASETS:
    runs = ALL.get(ds)
    if runs is None:
        S.append(f"- {DSN[ds]}: pending")
        continue
    r0 = next(iter(runs.values()))[0]
    freq = np.bincount(r0["y_test"], minlength=r0["n_cls"]) / len(r0["y_test"])
    S.append(f"- {DSN[ds]}: test n={len(r0['y_test'])}, val n={len(r0['y_val'])}; " + ", ".join(f"{n} {f:.3f}" for n, f in zip(names, freq)))
open(os.path.join(AN, "stats.md"), "w").write("\n".join(S) + "\n")
print("wrote", TAB, ASSETS, AN)
