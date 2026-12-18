#!/usr/bin/env python3
"""Check every qualitative claim of the ConvLatticeNet paper against the generated numbers.

    python3 src/inspect/lattice_check_claims.py

The prose takes its numbers from \\N{key} macros (tables/numbers_*.tex), but some sentences also
state a sign, an ordering or a count in words ("on every seed", "below or level on every dataset",
"the test-set interval excludes zero"). Each such sentence has one check here; run after
lattice_paper_numbers.py (regenerate.sh does). Exit status 1 if any claim no longer holds; the
sentence named in the failure must then be rewritten.
"""
from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "..", "..", "paper", "tables")
D: dict[str, str] = {}
for fn in ("numbers_results.tex", "numbers_costs.tex", "numbers_runtime.tex", "numbers_ci.tex"):
    for line in open(os.path.join(TAB, fn)):
        m = re.match(r"\\expandafter\\def\\csname N@(.*?)\\endcsname\{(.*)\}$", line)
        if m:
            v = m[2]
            D[m[1]] = v[len("\\ensuremath{"):-1] if v.startswith("\\ensuremath{") else v


def n(k: str) -> float:
    return float(D[k].replace("{,}", "").replace("<", ""))


def ci(k: str) -> tuple[float, float]:
    lo, hi = (float(x) for x in re.findall(r"[-+]?\d+\.\d+", D[k]))
    return lo, hi


def excl(k: str) -> bool:
    lo, hi = ci(k)
    return lo > 0 or hi < 0


DS6 = ("derma", "breast", "pneumonia", "organs", "retina", "blood")
FAILS: list[str] = []


def claim(where: str, ok: bool) -> None:
    print(("ok    " if ok else "FAIL  ") + where)
    if not ok:
        FAILS.append(where)


# ---- main text, results -------------------------------------------------------------------
claim("5.1: ConvLatticeNet ahead of or level with ConvBase on all six datasets",
      all(n(f"{d}.lat-base.auc") >= 0 for d in DS6))
claim("5.1: OrganSMNIST and BreastMNIST gain present on every seed",
      all(n(f"{d}.lat-base.auc.pos") == n(f"{d}.lat-base.auc.n") for d in ("organs", "breast")))
claim("5.1: null on PneumoniaMNIST (|mean| < 0.001)", abs(n("pneumonia.lat-base.auc.4")) < 0.001)
claim("5.1: BreastMNIST and RetinaMNIST seed t intervals include zero",
      not excl("breast.lat-base.auc.ci") and not excl("retina.lat-base.auc.ci"))
claim("5.1: balanced Brier worse on exactly the two binary tasks",
      D["lat-base.bbrier.worse.list"] == "BreastMNIST, PneumoniaMNIST")
lead = {d: n(f"{d}.lat-bestbase.auc") for d in DS6}
claim("5.1: ConvLatticeNet leads the baselines on the four smaller datasets",
      all(lead[d] > 0 for d in ("derma", "pneumonia", "retina", "breast")))
claim("5.1: lead largest on the two smallest (BreastMNIST, RetinaMNIST)",
      min(lead["breast"], lead["retina"]) > max(lead["derma"], lead["pneumonia"]))
claim("5.1/6.1: backbone leads on the three smallest, level (|d| <= 0.005) on DermaMNIST",
      all(n(f"{d}.base-bestbase.auc") > 0.005 for d in ("pneumonia", "retina", "breast"))
      and abs(n("derma.base-bestbase.auc")) <= 0.005)
claim("5.1/6.1: match the baselines on the two largest (|lead| <= 0.005)",
      abs(lead["organs"]) <= 0.005 and abs(lead["blood"]) <= 0.005)
claim("5.1: all five models at the same BloodMNIST AUC",
      len({D[f"blood.{m}.auc"] for m in ("base", "lat", "shuf", "sqz", "mnv")}) == 1)
claim("5.2: balanced Brier does not differ (pH > 0.05)", n("test.lat-base.bbrier.ph") > 0.05)
claim("5.2: AUC, AUPRC, balanced accuracy established (pH < 0.05)",
      all(D[f"test.lat-base.{k}.ph"].startswith("<") or n(f"test.lat-base.{k}.ph") < 0.05
          for k in ("auc", "auprc", "bacct")))
claim("5.2/abstract/6.4: random-effects AUC and AUPRC intervals include zero",
      not excl("re.lat-base.auc.ci") and not excl("re.lat-base.auprc.ci"))
claim("5.3: every model scores higher on DermaMNIST-C than on the official split",
      all(n(f"derma_c.{m}.auc") > n(f"derma.{m}.auc") for m in ("base", "lat", "wide", "dI", "dII", "shuf", "sqz", "mnv")))
claim("5.3: DermaMNIST-C AUC gain smaller, AUPRC gain as large or larger",
      n("derma_c.lat-base.auc.4") < n("derma.lat-base.auc.4") and n("derma_c.lat-base.auprc") >= n("derma.lat-base.auprc"))
claim("5.3: wider backbone close to ConvBase (|d| <= 0.011 everywhere)",
      all(abs(n(f"{d}.wide-base.auc")) <= 0.011 for d in DS6 + ("derma_c",)))
claim("5.3: ConvLatticeNet above the wider backbone on every seed (DermaMNIST, -C)",
      all(n(f"{d}.lat-wide.auc.pos") == n(f"{d}.lat-wide.auc.n") for d in ("derma", "derma_c")))
claim("5.3: dilation 4 ahead of dilation 1 on DermaMNIST", n("derma.lat-dI.auc") > 0)
claim("5.3: dilation 4 close to dilation 2 on DermaMNIST (|d| < lat-dI)",
      abs(n("derma.lat-dII.auc.4")) < n("derma.lat-dI.auc.4"))


def spread(d):
    a, b = n(f"{d}.lat-dI.auc.4"), n(f"{d}.lat-dII.auc.4")
    return max(abs(a), abs(b), abs(a - b))


claim("5.3: on breast/pneumonia/organs/blood the dilations differ by less than on DermaMNIST",
      all(spread(d) < spread("derma") for d in ("breast", "pneumonia", "organs", "blood")))
claim("5.3: on RetinaMNIST dilation 1 nominally best",
      n("retina.lat-dI.auc.4") < 0 and n("retina.lat-dII.auc.4") > n("retina.lat-dI.auc.4"))
claim("5.3: 5x5 level (|d|<=0.002), 3x3 below the 7x7 on DermaMNIST",
      abs(n("derma.lat-kV.auc")) <= 0.002 and n("derma.lat-kIII.auc") > 0)
claim("5.3: stage at 56x56 below or level on every dataset", all(n(f"{d}.lat-pos56.auc") >= 0 for d in DS6))
claim("5.3: CE: DermaMNIST gain on all three seeds", n("derma.lat.ce-base.ce.auc.pos") == 3)
claim("5.3: CE: PneumoniaMNIST behind on every seed", n("pneumonia.lat.ce-base.ce.auc.neg") == 3)
claim("6.4: CE: the other five datasets keep the sign", n("ce.lat-base.auc.meanpos.count") == 5)
claim("5.3: DermaMNIST, -C, OrganSMNIST: all three intervals exclude zero",
      all(excl(f"{d}.lat-base.auc.ci{s}") for d in ("derma", "derma_c", "organs") for s in ("seeds", "test", "both")))
claim("5.3: RetinaMNIST: test interval excludes zero, seed interval does not",
      excl("retina.lat-base.auc.citest") and not excl("retina.lat-base.auc.ciseeds"))
claim("5.3: BreastMNIST: test interval reaches zero (lower bound within 0.001 of it), seed interval wider",
      abs(ci("breast.lat-base.auc.citest4")[0]) < 0.001
      and ci("breast.lat-base.auc.ciseeds4")[1] - ci("breast.lat-base.auc.ciseeds4")[0]
      > ci("breast.lat-base.auc.citest4")[1] - ci("breast.lat-base.auc.citest4")[0])
claim("5.3: PneumoniaMNIST: every interval includes zero",
      not any(excl(f"pneumonia.lat-base.auc.ci{s}") for s in ("seeds", "test", "both")))
claim("5.3: DermaMNIST per-class gain largest on dermatofibroma", D["derma.lat-base.cauc.argmax"] == "DF")
claim("5.3: BreastMNIST malignant AP up, argmax recall down",
      n("breast.lat.rare.ap") > n("breast.base.rare.ap") and n("breast.lat.rare.recarg") < n("breast.base.rare.recarg"))
claim("5.3: RetinaMNIST grade-4 AP rises slightly, tuned recall falls",
      0 < n("retina.lat.rare.ap") - n("retina.base.rare.ap") < 0.05 and n("retina.lat.rare.rectau") < n("retina.base.rare.rectau"))
claim("5.4: learning curves: ahead on every seed at every fraction",
      all(n(f"{d}.lat.f{f}-base.f{f}.auc.pos") == n(f"{d}.lat.f{f}-base.f{f}.auc.n") for d in ("derma_c", "organs") for f in (10, 25, 50)))
claim("5.4: backbone's lead over ShuffleNetV2 larger at 10% than at 100% (DermaMNIST-C)",
      n("derma_c.base.f10-shuf.f10.auc") > n("derma_c.base-shuf.auc"))
claim("5.4: 1e-3 chosen for both proposed models on both datasets", n("lr.core.chosen1e3.count") == 4)
claim("5.4: every baseline prefers another rate", n("lr.base.changed.count") == 6)
gains = {(d, b): n(f"lr.{d}.{b}.gain") for d in ("breast", "retina") for b in ("shuf", "sqz", "mnv")}
claim("5.4: most baselines gain on test at their rate", sum(v > 0 for v in gains.values()) > len(gains) / 2)
claim("5.4: 'up to' = SqueezeNet on BreastMNIST, MobileNetV3 on RetinaMNIST",
      gains[("breast", "sqz")] == max(v for (d, _), v in gains.items() if d == "breast")
      and gains[("retina", "mnv")] == max(v for (d, _), v in gains.items() if d == "retina"))
claim("5.4/abstract: proposed models still lead every baseline at its own rate", n("lr.propvsbase.min") > 0)
claim("5.5: per-cell kernels no gain over per-cell affines",
      n("test.latefolddp-latefoldc.auc.d") >= 0 and n("test.latefolddp-latefoldd.auc.d") >= 0)
claim("5.5: zero padding ahead of wraparound", n("test.latefoldds-latefoldcs.auc.d4") > 0)
claim("5.5: ConvLatticeNet ahead of latefold_ds", n("test.lat-latefoldds.auc.d") > 0)
claim("5.5: BN/ReLU in the stage worse; GN/GELU in the backbone worse",
      n("test.latelocalbn-latelocal.auc.d") < 0 and n("test.latln-lat.auc.d") < 0)
claim("5.6: more MACs than ShuffleNetV2 and MobileNetV3-Small, slightly more than SqueezeNet",
      n("cost.convlattice.macs") > n("cost.squeezenet11.macs") > n("cost.shufflenetv2x05.macs")
      and n("cost.convlattice.macs") > n("cost.mobilenetv3small.macs"))
claim("5.6: CPU: slower than every baseline", n("rt.lat.cpuslowlo") > 1)
claim("5.6: GPU: faster than every baseline",
      all(n("rt.lat.gpums") < n(f"rt.{b}.gpums") for b in ("sqz", "mnv", "shuf")))
claim("5.6: peak memory higher for both proposed models (CPU and GPU)",
      all(min(n(f"rt.{m}.{k}") for m in ("base", "lat")) > n(f"rt.{b}.{k}")
          for b in ("shuf", "sqz", "mnv") for k in ("cpupeak", "gpupeak")))
claim("abstract: fewer than 100,000 parameters", n("cost.proposed.maxparams") < 100000)
# ---- supplement -----------------------------------------------------------------------------
claim("S: RetinaMNIST seed sd of ConvLatticeNet several (>=3) times the backbone's",
      n("retina.lat.auc.sd") >= 3 * n("retina.base.auc.sd"))
claim("S: laterality: femur recalls almost perfectly anticorrelated (r <= -0.9)", n("organs.femur.corr") <= -0.9)
claim("S: lung pair recognised far better than femur and kidney (ConvLatticeNet)",
      min(n("organs.lat.rec.7"), n("organs.lat.rec.8")) > max(n(f"organs.lat.rec.{j}") for j in (1, 2, 4, 5)))
claim("S: under GN/GELU the stage still ahead on BreastMNIST", n("breast.latln-baseln.auc") > 0)
claim("S: CE: ahead on the mean on fewer datasets than under ASL",
      n("ce.lat-base.auc.meanpos.count") <= n("lat-base.auc.meanpos.count"))

# ---- paired intervals of the controls and baselines (main 5.1/5.3/5.4, supplement S5) ---------
DS7 = DS6 + ("derma_c",)
claim("5.1/S5: ConvLatticeNet vs each baseline: interval excludes zero on every dataset except BloodMNIST",
      all(excl(f"{d}.lat-{b}.auc.ci") for d in DS7 if d != "blood" for b in ("shuf", "sqz", "mnv"))
      and not all(excl(f"blood.lat-{b}.auc.ci") for b in ("shuf", "sqz", "mnv")))
claim("5.3/S5: vs the wider backbone: interval excludes zero on DermaMNIST, -C, OrganSMNIST only",
      [d for d in DS7 if excl(f"{d}.lat-wide.auc.ci")] == ["derma", "organs", "derma_c"])
claim("5.3: the other datasets' intervals against ConvBase also include zero ('as it does against ConvBase')",
      not any(excl(f"{d}.lat-base.auc.ci") for d in ("breast", "pneumonia", "retina", "blood")))
claim("5.3/S5: dilation 4 vs 1 and 7x7 vs 3x3 intervals exclude zero on DermaMNIST",
      excl("derma.lat-dI.auc.ci") and excl("derma.lat-kIII.auc.ci"))
claim("S5: no other dataset separates the stage geometries (dilation, kernel width)",
      not any(excl(f"{d}.lat-{k}.auc.ci") for d in DS7 if d != "derma" for k in ("dI", "dII", "kIII", "kV")
              if f"{d}.lat-{k}.auc.ci" in D))
claim("5.3/S5: placement at 56x56: interval clear of zero on BreastMNIST, includes zero on RetinaMNIST",
      excl("breast.lat-pos56.auc.ci") and not excl("retina.lat-pos56.auc.ci"))
claim("S5: placement: lower end within 0.001 of zero on DermaMNIST, PneumoniaMNIST, OrganSMNIST",
      all(abs(ci(f"{d}.lat-pos56.auc.ci4")[0]) < 0.001 for d in ("derma", "pneumonia", "organs")))
claim("S5: RetinaMNIST: every control interval includes zero",
      not any(excl(f"retina.lat-{k}.auc.ci") for k in ("wide", "dI", "dII", "kIII", "kV", "pos56")))
claim("5.4/S5: learning curves (3 seeds): interval excludes zero on OrganSMNIST at every fraction and on "
      "DermaMNIST-C at 50% only",
      all(excl(f"organs.lat.f{f}-base.f{f}.auc.ci") for f in (10, 25, 50))
      and [f for f in (10, 25, 50) if excl(f"derma_c.lat.f{f}-base.f{f}.auc.ci")] == [50])
claim("5.4/S5: own learning rate: intervals exclude zero except ConvLatticeNet vs ShuffleNetV2 on RetinaMNIST",
      [(d, a, b) for d in ("breast", "retina") for a in ("lat", "base") for b in ("shuf", "sqz", "mnv")
       if not excl(f"lr.{d}.{a}-{b}.auc.ci")] == [("retina", "lat", "shuf")])
claim("S abstract: every run is listed by seed", n("runs.listed.ladder") + n("runs.listed.auc") == n("runs.total"))
claim("S2 figure: main runs + control runs = all runs", n("runs.paper") + n("runs.controls.total") == n("runs.total"))

print(f"\n{len(FAILS)} claim(s) failed" if FAILS else "\nall claims hold")
sys.exit(1 if FAILS else 0)
