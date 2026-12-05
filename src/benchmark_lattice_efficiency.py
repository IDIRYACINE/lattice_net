#!/usr/bin/env python3
"""Batch-one FP32 inference cost of ConvLatticeNet, its controls and the baselines at 224x224.

    <venv>/bin/python src/benchmark_lattice_efficiency.py --device cpu     (one thread)
    <venv>/bin/python src/benchmark_lattice_efficiency.py --device cuda    (on the GPU box)

Writes <paper>/analysis/runtime_<device>.json; src/inspect/lattice_runtime_table.py turns the two
files into tables/runtime_memory.tex and the \\N{rt....} macros of the text.

Timing: 20 warm-up and 100 timed passes, median and empirical 90th percentile. Peak memory: on
CUDA the maximum allocated during one forward pass (weights and input included); on the CPU the
running maximum of torch.profiler's live CPU tensor allocations during one forward pass (not RSS).
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

_SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

from models.baselines.small import build_baseline  # noqa: E402
from models.patchnet.net import build as build_patchnet  # noqa: E402

OUT = _SRC.parent / "paper" / "analysis"
INPUT_SHAPE = (1, 3, 224, 224)
WARMUP, REPEATS = 20, 100
MODELS = (("conv_base", "patchnet"), ("conv_lattice", "patchnet"), ("conv_base_wide", "patchnet"),
          ("conv_lattice_k7_d1", "patchnet"), ("conv_lattice_k7_d2", "patchnet"),
          ("shufflenet_v2_x05", "baseline"), ("squeezenet1_1", "baseline"), ("mobilenetv3_small", "baseline"))


def build(name, kind):
    return (build_patchnet(name, 2) if kind == "patchnet" else build_baseline(name, 2)).eval()


def cpu_peak(model, x):
    from torch.profiler import ProfilerActivity, profile
    with torch.inference_mode():
        model(x)
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            model(x)
    live = peak = 0
    for e in sorted(prof.events(), key=lambda e: e.time_range.start):
        live += e.self_cpu_memory_usage
        peak = max(peak, live)
    return peak


def time_cpu(model, x):
    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)
        out = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            model(x)
            out.append(1e3 * (time.perf_counter() - t0))
    return out


def run_cuda(model, x, dev):
    model, x = model.to(dev), x.to(dev)
    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        model(x)
        torch.cuda.synchronize(dev)
        peak = torch.cuda.max_memory_allocated(dev)
        out = []
        for _ in range(REPEATS):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            model(x)
            b.record()
            b.synchronize()
            out.append(a.elapsed_time(b))
    return peak, out


def cpu_name():
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:  # noqa: BLE001
        return platform.processor() or platform.machine()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("cpu", "cuda"), required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    meta = {"torch": torch.__version__, "platform": platform.platform(), "warmup": WARMUP, "repeats": REPEATS}
    if a.device == "cpu":
        torch.set_num_threads(1)
        meta.update(device=cpu_name(), threads=1)
    else:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is required for --device cuda")
        dev = torch.device("cuda")
        meta.update(device=torch.cuda.get_device_name(dev), cuda=torch.version.cuda)
    rows = {}
    for name, kind in MODELS:
        model = build(name, kind)
        x = torch.randn(INPUT_SHAPE)
        state = sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))
        if a.device == "cpu":
            peak, d = cpu_peak(model, x), time_cpu(model, x)
        else:
            peak, d = run_cuda(model, x, dev)
        d.sort()
        rows[name] = {"state_bytes": state, "peak_bytes": int(peak), "median_ms": statistics.median(d),
                      "p90_ms": d[math.ceil(0.9 * len(d)) - 1]}
        print(f"{name:22s} state {state / 2**20:6.2f} MiB  peak {peak / 2**20:7.2f} MiB  "
              f"median {rows[name]['median_ms']:8.3f} ms  p90 {rows[name]['p90_ms']:8.3f} ms")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"runtime_{a.device}.json"
    path.write_text(json.dumps({"meta": meta, "models": rows}, indent=1))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
