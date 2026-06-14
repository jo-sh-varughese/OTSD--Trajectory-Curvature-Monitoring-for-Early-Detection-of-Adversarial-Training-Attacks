#!/usr/bin/env python3
"""
benchmark_overhead.py — Measure OTSD runtime overhead.

Usage::

    python scripts/benchmark_overhead.py --trials 30 --model small_cnn
"""
import argparse, sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.monitor  import TrajectoryMonitor, TrajectoryMonitorConfig
from src.models   import build_model


def bench(fn, n=30, warmup=5):
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times[warmup:])
    return float(arr.mean()), float(arr.std())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--model",  default="small_cnn")
    p.add_argument("--batch",  type=int, default=16)
    args = p.parse_args()

    model = build_model(args.model, num_classes=10)
    opt   = torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.9)
    tmon  = TrajectoryMonitor(TrajectoryMonitorConfig())
    xb    = torch.randn(args.batch, 3, 32, 32)
    yb    = torch.randint(0, 10, (args.batch,))

    def train_step():
        model.train(); opt.zero_grad()
        F.cross_entropy(model(xb), yb).backward()
        opt.step()

    def curv_step():
        tmon.update(0, list(model.parameters()))

    base_ms, base_sd = bench(train_step, args.trials)
    curv_ms, curv_sd = bench(curv_step,  args.trials)
    full_ms = base_ms + curv_ms

    d = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {args.model}  params d={d:,}")
    print(f"Batch: {args.batch}  Trials: {args.trials}")
    print("─" * 50)
    print(f"Training step:        {base_ms:.2f} ± {base_sd:.2f} ms")
    print(f"Curvature monitor:    {curv_ms:.2f} ± {curv_sd:.2f} ms")
    print(f"  Overhead:           +{curv_ms/base_ms*100:.1f}%")
    print(f"OTSD full (Δ=20 amort.): +{(curv_ms + curv_ms*0.1)/base_ms*100:.1f}% est.")
    print("─" * 50)
    print(f"Recommendation: use lambda=1.0 (curv-only) for {curv_ms/base_ms*100:.1f}% overhead")


if __name__ == "__main__":
    main()
