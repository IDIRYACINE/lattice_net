#!/usr/bin/env python3
"""Pooled paired contrasts of the ConvLatticeNet paper under a random-intercept model.

    python3 src/inspect/lattice_mixed_effects.py        (standard library only)

Reviewer point: the 30 (dataset, seed) pairs of the Wilcoxon tests are not independent, since
the five seeds of one dataset share that dataset. Model each paired difference as

    d_ij = mu + u_i + e_ij,   u_i ~ N(0, s_d^2) (dataset i = 1..6),   e_ij ~ N(0, s_e^2) (seed j = 1..5).

The design is balanced (5 matched seeds on every dataset), so the REML estimate of mu is the mean
of the six dataset means, and its exact interval is the t interval on those six means with
5 degrees of freedom (one-way random-effects ANOVA). Datasets, not runs, are the replication
unit. Holm correction is applied within each contrast over its four metrics, as in the Wilcoxon table.

Reads  <paper>/analysis/all_runs.csv and tests.csv (for the contrast list)
Writes <paper>/analysis/mixed_effects.csv and prints a table.
"""
from __future__ import annotations

import csv
import math
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
AN = os.path.join(REPO, "paper", "analysis")
METRIC_COL = {"auc": "auc", "auprc": "auprc", "bbrier": "bal_brier", "bacct": "bacc_tau"}


def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-30 else 1e-30)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + aa / c if abs(c) > 1e-30 else 1e30
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + aa / c if abs(c) > 1e-30 else 1e30
        de = d * c
        h *= de
        if abs(de - 1) < 1e-12:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_two_sided_p(t, df):
    return betainc(df / 2, 0.5, df / (df + t * t))


def t_quantile(q, df):
    """Bisection on the two-sided p: returns t with P(|T| > t) = 2 * (1 - q)."""
    target = 2 * (1 - q)
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_two_sided_p(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def main() -> int:
    runs = {}
    for r in csv.DictReader(open(os.path.join(AN, "all_runs.csv"))):
        runs[(r["dataset"], r["model"], int(r["seed"]))] = r
    tests = list(csv.DictReader(open(os.path.join(AN, "tests.csv"))))

    rows = []
    for t in tests:
        a, b, metric = t["a"], t["b"], t["metric"]
        col = METRIC_COL[metric]
        per_ds = defaultdict(list)
        for (ds, m, seed), ra in runs.items():
            if m != a or (ds, b, seed) not in runs:
                continue
            per_ds[ds].append(float(ra[col]) - float(runs[(ds, b, seed)][col]))
        sizes = {len(v) for v in per_ds.values()}
        assert len(sizes) == 1, f"{t['contrast']}: unbalanced seeds {sizes}"
        n_seed, k = sizes.pop(), len(per_ds)
        means = [st.mean(v) for v in per_ds.values()]
        mu = st.mean(means)
        se = st.stdev(means) / math.sqrt(k)
        df = k - 1
        tstat = mu / se if se > 0 else math.inf
        p = t_two_sided_p(tstat, df) if se > 0 else 0.0
        half = t_quantile(0.975, df) * se
        msw = st.mean(st.variance(v) for v in per_ds.values())
        s_d2 = max(0.0, st.variance(means) - msw / n_seed)
        rows.append(dict(family=t["family"], contrast=t["contrast"], a=a, b=b, metric=metric,
                         datasets=k, seeds=n_seed, mu=mu, ci_lo=mu - half, ci_hi=mu + half,
                         t=tstat, df=df, p=p, sd_dataset=math.sqrt(s_d2), sd_seed=math.sqrt(msw),
                         wilcoxon_p=float(t["p"]), wilcoxon_ph=float(t["ph"])))
    # Holm within each contrast over its four metrics (same families as make_lattice_tables.py)
    for label in dict.fromkeys(r["contrast"] for r in rows):
        fam = [r for r in rows if r["contrast"] == label]
        for r, ph in zip(fam, holm([r["p"] for r in fam])):
            r["ph"] = ph

    out = os.path.join(AN, "mixed_effects.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    print(f"{'contrast':55s} {'metric':6s} {'mu':>8s} {'95% CI':>20s} {'p':>7s} {'p_H':>7s} "
          f"{'sd_ds':>7s} {'sd_seed':>7s} | {'Wil p':>7s} {'Wil pH':>7s}")
    for r in rows:
        print(f"{r['contrast']:55s} {r['metric']:6s} {r['mu']:+8.4f} [{r['ci_lo']:+8.4f}, {r['ci_hi']:+8.4f}] "
              f"{r['p']:7.4f} {r['ph']:7.4f} {r['sd_dataset']:7.4f} {r['sd_seed']:7.4f} | "
              f"{r['wilcoxon_p']:7.4f} {r['wilcoxon_ph']:7.4f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
