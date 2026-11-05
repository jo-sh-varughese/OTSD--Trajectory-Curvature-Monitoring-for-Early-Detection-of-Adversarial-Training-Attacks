#!/usr/bin/env python3
"""
run_cusum_fpr_sweep.py — Benign-only (no attack) characterization of the
CUSUM detector's statistic (see run_cusum_experiment.py), used to verify
its AUROC advantage is not a monotonic time-drift artifact and to
calibrate a deployable alert threshold. Reports the max CUSUM value
reached over each benign run, across seeds.

Usage::

    python scripts/run_cusum_fpr_sweep.py --dataset cifar10 --seeds 10
    python scripts/run_cusum_fpr_sweep.py --dataset mnist_synthetic --seeds 10
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig
from src.monitor._calibration import CalibratedEWMA
from src.models import build_model


def run_one(seed, args):
    torch.manual_seed(seed); np.random.seed(seed)

    if args.dataset == "cifar10":
        from scripts.run_real_data_experiment import cifar_resnet18, get_loader
        loader = get_loader("cifar10", args.batch_size, args.n_subset, seed)
        model = cifar_resnet18(10)
    else:
        from scripts.run_experiment import make_dataset
        loader = DataLoader(make_dataset(10, 96, 32, seed), args.batch_size, shuffle=True, drop_last=True)
        model = build_model("small_cnn", 10)

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=args.beta))
    ewma = CalibratedEWMA(warmup_steps=args.warmup, decay=0.10)
    cusum = 0.0
    max_cusum = 0.0

    it = iter(loader)
    for step in range(args.steps):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(loader); xb, yb = next(it)

        model.train(); opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()
        opt.step()

        cs = tmon.update(step, list(model.parameters()))
        raw = cs.curvature_score if cs else 0.0
        z, in_wm = ewma.update(raw)
        if not in_wm:
            cusum = max(0.0, cusum + (z - args.cusum_k))
            max_cusum = max(max_cusum, cusum)

    return max_cusum


def main():
    p = argparse.ArgumentParser(description="CUSUM benign-only FPR characterization")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "mnist_synthetic"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--cusum-k", type=float, default=0.5, dest="cusum_k")
    args = p.parse_args()

    if args.dataset == "cifar10":
        args.warmup, args.steps = 6, 30
        args.batch_size, args.n_subset, args.lr = 32, 2000, 0.02
    else:
        args.warmup, args.steps = 8, 35
        args.batch_size, args.n_subset, args.lr = 16, None, 0.08

    print(f"Benign-only {args.dataset} runs, {args.seeds} seeds, no attack, CUSUM k={args.cusum_k}")
    print("-" * 70)
    max_cusums = [run_one(s, args) for s in range(args.seeds)]
    for s, m in enumerate(max_cusums):
        print(f"  seed={s}  max_cusum_reached={m:.4f}")
    print("-" * 70)
    print(f"Mean max CUSUM (benign): {np.mean(max_cusums):.4f} +/- {np.std(max_cusums):.4f}")
    print(f"Max across all seeds: {np.max(max_cusums):.4f}")


if __name__ == "__main__":
    main()
