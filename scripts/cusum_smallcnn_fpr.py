#!/usr/bin/env python3
"""
cusum_smallcnn_fpr.py — Benign-only (no attack) sanity check for CUSUM at
SmallCNN scale, mirroring trace_cusum_fpr.py's CIFAR-10 check. Verifies
the striking 0.94-0.99 AUROC result isn't a monotonic time-drift artifact.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig
from src.monitor._calibration import CalibratedEWMA
from src.models import build_model
from scripts.run_experiment import make_dataset

WARMUP, STEPS, THRESHOLD, LR = 8, 35, 1.8, 0.08
BETA = 0.0
CUSUM_K = 0.5
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def run_one(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    loader = DataLoader(make_dataset(10, 96, 32, seed), 16, shuffle=True, drop_last=True)
    model = build_model("small_cnn", 10)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=BETA))
    ewma = CalibratedEWMA(warmup_steps=WARMUP, decay=0.10)
    cusum = 0.0
    max_cusum = 0.0

    it = iter(loader)
    for step in range(STEPS):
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
            cusum = max(0.0, cusum + (z - CUSUM_K))
            max_cusum = max(max_cusum, cusum)

    return max_cusum


def main():
    print(f"Benign-only SmallCNN runs, {SEEDS} seeds, no attack, CUSUM k={CUSUM_K}")
    print("-" * 70)
    max_cusums = [run_one(s) for s in range(SEEDS)]
    for s, m in enumerate(max_cusums):
        print(f"  seed={s}  max_cusum_reached={m:.4f}")
    print("-" * 70)
    print(f"Mean max CUSUM (benign): {np.mean(max_cusums):.4f} +/- {np.std(max_cusums):.4f}")
    print(f"Max across all seeds: {np.max(max_cusums):.4f}")


if __name__ == "__main__":
    main()
