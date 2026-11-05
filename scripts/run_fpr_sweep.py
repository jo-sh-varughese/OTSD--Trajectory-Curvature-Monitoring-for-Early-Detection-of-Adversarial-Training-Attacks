#!/usr/bin/env python3
"""
run_fpr_sweep.py — Sweep the alert threshold tau on purely benign (no
attack) runs and report the resulting false-positive rate.

This script did not previously exist: the FPR-vs-threshold table quoted in
earlier drafts of README.md and the paper was carried over from the
project's original text without a script anyone could point to that
produced it. This script closes that gap; its output is what the paper's
FPR table now reports.

Usage::

    python scripts/run_fpr_sweep.py --seeds 10 --thresholds 1.5 1.8 2.0 2.5
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig, OTSDDetector, DetectorConfig
from src.models import build_model
from scripts.run_experiment import make_dataset


def run_one(threshold: float, seed: int, args) -> float:
    torch.manual_seed(seed); np.random.seed(seed)
    NC, S, WM = 10, args.steps, args.warmup
    loader = DataLoader(make_dataset(NC, 96, 32, seed), args.batch_size,
                         shuffle=True, drop_last=True)
    model = build_model(args.model, NC)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3))
    det = OTSDDetector(DetectorConfig(warmup_steps=WM, alert_threshold=threshold,
                                       confirm_steps=1, fusion_lambda=1.0, ewma_decay=0.10))

    it = iter(loader)
    for step in range(S):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(loader); xb, yb = next(it)
        model.train(); opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()
        opt.step()
        cs = tmon.update(step, list(model.parameters()))
        det.update(step, cs)

    return det.false_positive_rate(S)  # no attack ever occurs


def main():
    p = argparse.ArgumentParser(description="OTSD FPR-vs-threshold sweep (benign runs only)")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--thresholds", type=float, nargs="+", default=[1.5, 1.8, 2.0, 2.5])
    p.add_argument("--model", default="small_cnn")
    p.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    p.add_argument("--lr", type=float, default=0.08)
    args = p.parse_args()

    print(f"OTSD FPR sweep | {args.seeds} seeds | {args.steps} steps | benign only")
    print("=" * 55)
    for tau in args.thresholds:
        fprs = [run_one(tau, seed, args) for seed in range(args.seeds)]
        print(f"tau={tau:4.2f}  FPR={np.mean(fprs):.4f}  (min={min(fprs):.4f}, max={max(fprs):.4f})")


if __name__ == "__main__":
    main()
