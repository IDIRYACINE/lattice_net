#!/usr/bin/env python3
"""Paired 95% intervals for the control and baseline comparisons, and the per-seed AUC of every
run that the per-dataset "every run" tables (make_lattice_tables.py) do not list.

    <venv>/bin/python src/inspect/lattice_paired_ci.py

Run after lattice_paper_numbers.py: reads analysis/paper_numbers.csv (every run, written there)
and tables/numbers_results.tex (to check that each difference and interval printed here is the
one the prose quotes through its \\N{...} macro). Needs neither the dumps nor DATA_ROOT.

Writes, under <paper>/tables/:
  ci_controls.tex    ConvLatticeNet minus each stage control, and minus ConvBase on the learning
                     curves: mean paired AUC difference, seeds positive, 95% t interval over seeds
  ci_baselines.tex   both proposed models minus each lightweight baseline, under the shared
                     protocol and with the learning rate chosen per model
  seeds_controls.tex, seeds_baselines.tex, seeds_followup.tex
                     test AUC of every control, baseline, DermaMNIST-C, learning-curve,
                     learning-rate and cross-entropy run, by seed
  numbers_ci.tex     \\N{runs.listed.*}: how many runs each group of per-seed tables lists
"""
from __future__ import annotations

import csv
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lattice_common as lc  # noqa: E402

SEEDS = lc.SEEDS
SEEDS3 = (42, 123, 456)
DS6 = ("derma", "breast", "pneumonia", "organs", "retina", "blood")
DS7 = DS6 + ("derma_c",)
DSN = {"derma": "DermaMNIST", "breast": "BreastMNIST", "pneumonia": "PneumoniaMNIST", "organs": "OrganSMNIST",
       "retina": "RetinaMNIST", "blood": "BloodMNIST", "derma_c": "DermaMNIST-C"}
MK = {"conv_base": "base", "conv_lattice": "lat", "conv_base_wide": "wide", "conv_lattice_k7_d1": "dI",
      "conv_lattice_k7_d2": "dII", "conv_lattice_k3_d4": "kIII", "conv_lattice_k5_d4": "kV",
      "conv_lattice_56": "pos56", "shufflenet_v2_x05": "shuf", "squeezenet1_1": "sqz", "mobilenetv3_small": "mnv"}
CORE = ("conv_base", "conv_lattice")
CONTROLS = ("conv_base_wide", "conv_lattice_k7_d1", "conv_lattice_k7_d2", "conv_lattice_k3_d4",
            "conv_lattice_k5_d4", "conv_lattice_56")
BASELINES = ("shufflenet_v2_x05", "squeezenet1_1", "mobilenetv3_small")
LADDER_N = 13                       # configurations listed by the per-dataset "every run" tables
DISP = {"conv_base": "\\base{}", "conv_lattice": "\\model{}", "conv_base_wide": "wide",
        "conv_lattice_k7_d1": "$7{\\times}7$/1", "conv_lattice_k7_d2": "$7{\\times}7$/2",
        "conv_lattice_k3_d4": "$3{\\times}3$/4", "conv_lattice_k5_d4": "$5{\\times}5$/4",
        "conv_lattice_56": "at $56^2$", "shufflenet_v2_x05": "ShuffleNetV2 $\\times0.5$",
        "squeezenet1_1": "SqueezeNet 1.1", "mobilenetv3_small": "MobileNetV3-Small"}
SHORT = {"shufflenet_v2_x05": "ShuffleNetV2", "squeezenet1_1": "SqueezeNet", "mobilenetv3_small": "MobileNetV3"}
FRACS = (10, 25, 50)
CURVE_DS = ("derma_c", "organs")
LR_DS = ("breast", "retina")
LRS = ("0.0001", "0.0003", "0.001", "0.003", "0.01")
LR_TEX = {"0.0001": "10^{-4}", "0.0003": "3\\times10^{-4}", "0.001": "10^{-3}", "0.003": "3\\times10^{-3}",
          "0.01": "10^{-2}"}


def lr_tag(lr: str) -> str:
    return "" if lr == "0.001" else f"_lr{lr.replace('.', 'p')}"


# ------------------------------------------------------------------------ inputs ---

RUNS: dict = defaultdict(dict)       # (dataset, model, tag) -> {seed: row}
for r in csv.DictReader(open(os.path.join(lc.AN, "paper_numbers.csv"))):
    RUNS[(r["dataset"], r["model"], r["tag"])][int(r["seed"])] = dict(auc=float(r["auc"]), val=float(r["val_auc"]))
N_RUNS = sum(len(c) for c in RUNS.values())

MACRO: dict = {}
for line in open(os.path.join(lc.TAB, "numbers_results.tex")):
    m = re.match(r"\\expandafter\\def\\csname N@(.*?)\\endcsname\{(.*)\}$", line)
    if m:
        MACRO[m[1]] = m[2]

LISTED: set = set()                  # runs printed by the per-seed tables of this script
CHECKED = 0


def cell(ds, model, tag="", seeds=SEEDS):
    c = RUNS.get((ds, model, tag), {})
    return {s: c[s] for s in seeds if s in c}


def paired(a, b):
    return [a[s]["auc"] - b[s]["auc"] for s in sorted(set(a) & set(b))]


def signed(v, d=3):
    r = round(v, d)
    return f"{0.0:.{d}f}" if r == 0 else f"{r:+.{d}f}".replace("-", "$-$")


def macro_numbers(key):
    return [float(x) for x in re.findall(r"[-+]?\d+\.\d+", MACRO[key])]


def diff_cells(a, b, key, n_expected):
    """('+0.024 (5/5)', '[+0.021, +0.026]') of a - b. The printed values are those of the prose
    macros `key` and `key.ci` (computed from the dumps at full precision); the values recomputed
    here from the 5-decimal csv must agree with them to within the csv's rounding."""
    global CHECKED
    d = paired(a, b)
    assert len(d) == n_expected, (key, len(d))
    m, lo, hi = lc.t_interval(d)
    (pm,), (plo, phi) = macro_numbers(key), macro_numbers(key + ".ci")
    for mine, printed in ((m, pm), (lo, plo), (hi, phi)):
        assert abs(mine - printed) < 5.2e-4, f"{key}: prose macro {printed} vs {mine:.5f} computed here"
        CHECKED += 1
    top = f"{signed(pm)} ({sum(x > 0 for x in d)}/{len(d)})"
    if plo > 0 or phi < 0:           # bold: the interval, as printed, excludes zero
        top = f"\\textbf{{{top}}}"
    return top, f"{{\\scriptsize [{signed(plo)}, {signed(phi)}]}}"


def write(fname, lines):
    with open(os.path.join(lc.TAB, fname), "w") as fh:
        fh.write("% GENERATED by src/inspect/lattice_paired_ci.py -- do not edit.\n" + "\n".join(lines) + "\n")


def head(caption, label, spec, pos="t"):
    return [f"\\begin{{table*}}[{pos}]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
            "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}", "\\renewcommand{\\arraystretch}{1.1}",
            "\\begin{adjustbox}{max width=\\linewidth}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule"]


FOOT = ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}"]


# ------------------------------------------------------------- interval tables ---

def ci_controls_table():
    L = head("Paired test-AUC differences with the number of seeds on which they are positive and, below, the "
             "$95\\%$ $t$ interval over the matched seeds. Bold: the interval excludes zero. "
             "(a) five seeds; (b) three seeds.", "tab:ci_controls", "@{}l" + "c" * 6 + "@{}")
    L += ["\\multicolumn{7}{@{}l}{\\emph{(a) \\model{} minus each control on the stage}} \\\\",
          "\\textbf{Dataset} & " + " & ".join(f"\\textbf{{{DISP[m]}}}" for m in CONTROLS) + " \\\\", "\\midrule"]
    for ds in DS7:
        top, bot = [DSN[ds]], [""]
        for m in CONTROLS:
            other = cell(ds, m)
            if not other:
                top.append("--")
                bot.append("")
                continue
            t, b = diff_cells(cell(ds, "conv_lattice"), other, f"{ds}.lat-{MK[m]}.auc", 5)
            top.append(t)
            bot.append(b)
        if ds == "derma_c":
            L.append("\\midrule")
        L += [" & ".join(top) + " \\\\", " & ".join(bot) + " \\\\"]
    L += ["\\midrule", "\\multicolumn{7}{@{}l}{\\emph{(b) \\model{} minus \\base{} on nested training subsets}} \\\\",
          " & \\multicolumn{3}{c}{\\textbf{DermaMNIST-C}} & \\multicolumn{3}{c}{\\textbf{OrganSMNIST}} \\\\",
          "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
          "\\textbf{Training fraction} & " + " & ".join(f"\\textbf{{{f}\\%}}" for f in FRACS * 2) + " \\\\", "\\midrule"]
    top, bot = ["$\\Delta$ AUC"], [""]
    for ds in CURVE_DS:
        for f in FRACS:
            tag = f"_f{f:02d}"
            t, b = diff_cells(cell(ds, "conv_lattice", tag, SEEDS3), cell(ds, "conv_base", tag, SEEDS3),
                              f"{ds}.lat.f{f}-base.f{f}.auc", 3)
            top.append(t)
            bot.append(b)
    L += [" & ".join(top) + " \\\\", " & ".join(bot) + " \\\\"]
    write("ci_controls.tex", L + FOOT)


def chosen_rate(ds, model):
    """The rate with the best mean validation AUC, as in lattice_paper_numbers.py."""
    val = {lr: float(np.mean([r["val"] for r in cell(ds, model, lr_tag(lr)).values()])) for lr in LRS}
    best = max(val, key=val.get)
    assert MACRO[f"lr.{ds}.{MK[model]}.chosen"] == lc._m(LR_TEX[best]), (ds, model, best)
    return best


def ci_baselines_table():
    pairs = [(a, b) for a in ("conv_lattice", "conv_base") for b in BASELINES]
    L = head("Paired test-AUC differences against the lightweight baselines (five matched seeds): mean, seeds "
             "positive and, below, the $95\\%$ $t$ interval over seeds. Bold: the interval excludes zero.",
             "tab:ci_baselines", "@{}l" + "c" * 6 + "@{}")
    L += [" & \\multicolumn{3}{c}{\\textbf{\\model{} minus}} & \\multicolumn{3}{c}{\\textbf{\\base{} minus}} \\\\",
          "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
          "\\textbf{Dataset} & " + " & ".join(f"\\textbf{{{SHORT[b]}}}" for _, b in pairs) + " \\\\", "\\midrule",
          "\\multicolumn{7}{@{}l}{\\emph{(a) Shared protocol, learning rate $10^{-3}$}} \\\\"]
    for ds in DS7:
        top, bot = [DSN[ds]], [""]
        for a, b in pairs:
            t, c = diff_cells(cell(ds, a), cell(ds, b), f"{ds}.{MK[a]}-{MK[b]}.auc", 5)
            top.append(t)
            bot.append(c)
        L += [" & ".join(top) + " \\\\", " & ".join(bot) + " \\\\"]
    L += ["\\midrule", "\\multicolumn{7}{@{}l}{\\emph{(b) Learning rate chosen on validation for every model}} \\\\"]
    for ds in LR_DS:
        top, bot = [DSN[ds]], [""]
        for a, b in pairs:
            t, c = diff_cells(cell(ds, a, lr_tag(chosen_rate(ds, a))), cell(ds, b, lr_tag(chosen_rate(ds, b))),
                              f"lr.{ds}.{MK[a]}-{MK[b]}.auc", 5)
            top.append(t)
            bot.append(c)
        L += [" & ".join(top) + " \\\\", " & ".join(bot) + " \\\\"]
    write("ci_baselines.tex", L + FOOT)


# -------------------------------------------------------------- per-seed tables ---

def seed_row(first, second, ds, model, tag, seeds):
    c = cell(ds, model, tag, seeds)
    assert len(c) == len(seeds), (ds, model, tag, sorted(c))
    for s in c:
        key = (ds, model, tag, s)
        assert key not in LISTED, key
        LISTED.add(key)
    v = [c[s]["auc"] for s in seeds]
    pm = f"{np.mean(v):.3f}{{\\scriptsize$\\pm${np.std(v, ddof=1):.3f}}}"
    return " & ".join([first, second] + [f"{x:.4f}" for x in v] + [pm]) + " \\\\"


def seed_head(caption, label, second, seeds, pos="p"):
    L = head(caption, label, "@{}ll" + "c" * len(seeds) + "c@{}", pos)
    return L + ["\\textbf{Dataset} & \\textbf{" + second + "} & " + " & ".join(f"\\textbf{{seed {s}}}" for s in seeds)
                + " & \\textbf{mean$\\pm$std} \\\\", "\\midrule"]


def block(L, ds_name, rows):
    """rows: (label, dataset, model, tag, seeds); the dataset name is printed on the first row only."""
    for i, (lab, ds, m, tag, seeds) in enumerate(rows):
        L.append(seed_row(ds_name if i == 0 else "", lab, ds, m, tag, seeds))
    L.append("\\midrule")


def seeds_tables():
    L = seed_head("Test AUC of every run of the six control models on the stage (Table~\\ref{M-tab:controls_stage}), "
                  "by seed.", "tab:seeds_controls", "Control", SEEDS)
    for ds in DS7:
        block(L, DSN[ds], [(DISP[m], ds, m, "", SEEDS) for m in CONTROLS if cell(ds, m)])
    write("seeds_controls.tex", L[:-1] + FOOT)

    L = seed_head("Test AUC of every run of the three lightweight baselines under the shared protocol, and of all "
                  "five models on DermaMNIST-C, by seed.", "tab:seeds_baselines", "Model", SEEDS)
    for ds in DS6:
        block(L, DSN[ds], [(DISP[m], ds, m, "", SEEDS) for m in BASELINES])
    block(L, DSN["derma_c"], [(DISP[m], "derma_c", m, "", SEEDS) for m in CORE + BASELINES])
    write("seeds_baselines.tex", L[:-1] + FOOT)

    five = CORE + BASELINES
    L = seed_head("Test AUC of every learning-curve run (Table~\\ref{M-tab:controls_data}a) and every cross-entropy "
                  "run (Table~\\ref{tab:ce_control}), by seed.", "tab:seeds_followup", "Model", SEEDS3)
    for ds in CURVE_DS:
        for f in FRACS:
            block(L, f"{DSN[ds]}, {f}\\%", [(DISP[m], ds, m, f"_f{f:02d}", SEEDS3) for m in five])
    for i, ds in enumerate(DS6):
        block(L, f"{DSN[ds]}, CE", [(DISP[m], ds, m, "_ce", SEEDS3) for m in CORE])
    write("seeds_followup.tex", L[:-1] + FOOT)

    L = seed_head("Test AUC of every run of the learning-rate search (Table~\\ref{M-tab:controls_data}b), by seed; "
                  "the runs at $10^{-3}$ are those of the main tables.", "tab:seeds_lr", "Model, rate", SEEDS)
    for ds in LR_DS:
        for m in five:
            block(L, f"{DSN[ds]}" , [(f"{DISP[m]}, ${LR_TEX[lr]}$", ds, m, lr_tag(lr), SEEDS)
                                     for lr in LRS if lr != "0.001"])
    write("seeds_lr.tex", L[:-1] + FOOT)


def main() -> int:
    ci_controls_table()
    ci_baselines_table()
    seeds_tables()
    # every run is listed once: the 13 ablation configurations by make_lattice_tables.py, the rest here
    ladder = sum(len(c) for (ds, m, tag), c in RUNS.items()
                 if tag == "" and ds in DS6 and m not in CONTROLS + BASELINES)
    assert ladder == LADDER_N * len(DS6) * len(SEEDS), ladder
    assert ladder + len(LISTED) == N_RUNS, (ladder, len(LISTED), N_RUNS)
    assert lc.fint(N_RUNS) == MACRO["runs.total"], (N_RUNS, MACRO["runs.total"])
    N = lc.Numbers("src/inspect/lattice_paired_ci.py")
    N.put("runs.listed.ladder", lc.fint(ladder))
    N.put("runs.listed.auc", lc.fint(len(LISTED)))
    N.put("runs.controls.total", lc.fint(N_RUNS - int(MACRO["runs.paper"][len("\\ensuremath{"):-1])))
    print("wrote", N.write("numbers_ci.tex"))
    print(f"{CHECKED} differences and intervals equal to the prose macros; "
          f"{ladder} + {len(LISTED)} = {N_RUNS} runs listed by seed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
