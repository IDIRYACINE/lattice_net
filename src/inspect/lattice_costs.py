#!/usr/bin/env python3
"""Parameter and multiply-accumulate counts of every model in the ConvLatticeNet paper.

    <venv>/bin/python src/inspect/lattice_costs.py

Builds each model on the CPU (no weights needed) and counts with the repository's own counter,
src/models/patchnet/preflight.count_macs (convolutions, linear layers, the MaxBlurPool blur and
the LatticeMix operator; normalisation, activation, pooling comparisons and residual additions
excluded). Writes

    paper/model_macs.json          {model: {"macs": int, "params2": int, "params": {n_cls: int}}}
                                   (read by src/inspect/make_lattice_tables.py for the MAC column)
    <paper>/tables/numbers_costs.tex   number macros for the prose (\\N{cost....})
"""
from __future__ import annotations

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)

from models.patchnet.net import IMG, build  # noqa: E402
from models.patchnet.preflight import count_macs, n_params  # noqa: E402
from models.baselines.small import build_baseline  # noqa: E402
import lattice_common as lc  # noqa: E402

PATCHNET = ("conv_base", "latelocal", "latefold_ds", "latefold_cs", "latefold_dp", "latefold_c", "latefold_d",
            "conv_lattice", "conv_lattice_pre", "conv_lattice2", "latelocal_bn", "conv_base_ln", "conv_lattice_ln",
            "conv_base_wide", "conv_lattice_k7_d1", "conv_lattice_k7_d2",
            "conv_lattice_k3_d4", "conv_lattice_k5_d4", "conv_lattice_56")
BASELINES = ("shufflenet_v2_x05", "squeezenet1_1", "mobilenetv3_small")
CLASS_COUNTS = (2, 5, 7, 8, 11)          # breast/pneumonia, retina, derma, blood, organs


def check_architecture_table(out: dict) -> None:
    """tables/architecture.tex is laid out by hand: assert that its per-layer parameters and MACs add up
    to its totals, and that the totals equal the counts of the models as built, at every class count."""
    import re
    rows = open(os.path.join(lc.TAB, "architecture.tex")).read().split("\\\\")
    num = lambda s: int(s.replace("{,}", "").strip())  # noqa: E731
    p_body, m_body, p_stage, m_stage, totals = 0, 0, 0, 0, {}
    for row in rows:
        cols = [c.strip() for c in row.split("&")]
        if len(cols) != 4:
            continue
        if "total" in cols[0]:
            p = re.fullmatch(r"\$([\d{},]+) \+ 81C\$", cols[2])
            m = re.fullmatch(r"\$([\d{},]+) \+ 80C\$", cols[3])
            assert p and m, cols
            totals["lattice" if "model" in cols[0] else "base"] = (num(p[1]), num(m[1]))
            continue
        if not re.fullmatch(r"[\d{},]+", cols[2] or "-"):
            continue
        p, m = num(cols[2]), (num(cols[3]) if re.fullmatch(r"[\d{},]+", cols[3]) else 0)
        if "rowcolor" in cols[0]:
            p_stage, m_stage = p_stage + p, m_stage + m
        else:
            p_body, m_body = p_body + p, m_body + m
    for cols in (r.split("&") for r in rows):          # MaxBlurPool rows: MACs only
        if len(cols) == 4 and "MaxBlurPool" in cols[0]:
            m_body += num(cols[3])
    assert totals["base"] == (p_body, m_body), (totals["base"], p_body, m_body)
    assert totals["lattice"] == (p_body + p_stage, m_body + m_stage), (totals["lattice"], p_stage, m_stage)
    for name, key in (("conv_base", "base"), ("conv_lattice", "lattice")):
        for k, v in out[name]["params"].items():
            assert v == totals[key][0] + 81 * k, (name, k, v, totals[key][0] + 81 * k)
        assert out[name]["macs"] == totals[key][1] + 80 * 2, (name, out[name]["macs"], totals[key][1] + 160)
    print("tables/architecture.tex: per-layer rows sum to the totals, totals equal the built models")


def main() -> int:
    torch.manual_seed(0)
    x = torch.randn(1, 3, IMG, IMG)
    out, N = {}, lc.Numbers("src/inspect/lattice_costs.py")
    for name in PATCHNET + BASELINES:
        make = (lambda k: build_baseline(name, k)) if name in BASELINES else (lambda k: build(name, k))
        params = {k: n_params(make(k)) for k in CLASS_COUNTS}
        macs = count_macs(make(2).eval(), x)
        out[name] = {"macs": macs, "params2": params[2], "params": params}
        key = name.replace("_", "")
        N.put(f"cost.{key}.params", lc.fint(params[2]))
        N.put(f"cost.{key}.paramsk", lc.fnum(params[2] / 1e3, 1))
        N.put(f"cost.{key}.paramsm", lc.fnum(params[2] / 1e6, 2))
        N.put(f"cost.{key}.macs", lc.fnum(macs / 1e6, 1))
        N.put(f"cost.{key}.kb", lc.fint(round(params[2] * 4 / 1e3)))
        print(f"{name:20s} params@2 {params[2]:>10,}  MACs {macs / 1e6:8.1f}M  params by class count {params}")

    b, l = out["conv_base"], out["conv_lattice"]
    N.put("cost.stage.params", lc.fint(l["params2"] - b["params2"]))
    N.put("cost.stage.macs", lc.fnum((l["macs"] - b["macs"]) / 1e6, 2))
    N.put("cost.stage.macspct", lc.fnum(100 * (l["macs"] / b["macs"] - 1), 1))
    N.put("cost.stage.paramspct", lc.fnum(100 * (l["params2"] / b["params2"] - 1), 1))
    w = out["conv_base_wide"]
    N.put("cost.wide.paramsgap", lc.fint(abs(w["params2"] - l["params2"])))
    maxp = max(v for m in ("conv_lattice", "conv_base") for v in out[m]["params"].values())
    N.put("cost.proposed.maxparams", lc.fint(maxp))
    assert maxp < 100_000, "the paper states fewer than 100,000 parameters at every class count"
    # baseline parameters relative to conv_lattice, over the class counts of the six datasets
    ratios = [out[bl]["params"][k] / out["conv_lattice"]["params"][k] for bl in BASELINES for k in CLASS_COUNTS]
    N.put("cost.baselines.ratiolo", lc.fnum(min(ratios), 1))
    N.put("cost.baselines.ratiohi", lc.fnum(max(ratios), 1))
    ratios_b = [out[bl]["params"][k] / out["conv_base"]["params"][k] for bl in BASELINES for k in CLASS_COUNTS]
    N.put("cost.baselinesbase.ratiolo", lc.fnum(min(ratios_b), 1))
    N.put("cost.baselinesbase.ratiohi", lc.fnum(max(ratios_b), 1))

    if os.path.exists(os.path.join(lc.TAB, "architecture.tex")):   # the paper's hand-laid table
        check_architecture_table(out)
    os.makedirs(os.path.join(REPO, "paper"), exist_ok=True)
    with open(os.path.join(REPO, "paper", "model_macs.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote paper/model_macs.json and", N.write("numbers_costs.tex"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
