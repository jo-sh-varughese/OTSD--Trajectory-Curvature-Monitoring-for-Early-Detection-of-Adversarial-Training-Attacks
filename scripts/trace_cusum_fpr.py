#!/usr/bin/env python3
"""
trace_cusum_fpr.py — Sanity check for trace_cusum.py's strong result
(0.963 mean AUROC on CIFAR-10 malicious_ft, vs Mahalanobis 0.822): CUSUM's
statistic S_t = max(0, S_{t-1} + (z_t - k)) is monotonically non-decreasing
except on resets. If it drifts upward over ANY run regardless of whether
an attack occurs, the "good AUROC" would be an artifact of "later in the
run" correlating with the positive class, not genuine attack detection.
Runs a fully BENIGN (no attack module active) CIFAR-10/ResNet-18 training
run and reports the CUSUM statistic's trajectory and false-positive rate.
If S_t stays low/resets throughout with no attack, the finding is real.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig
from src.monitor._calibration import CalibratedEWMA
from scripts.run_real_data_experiment import cifar_resnet18, get_loader

WARMUP, STEPS, THRESHOLD = 6, 30, 1.8
BATCH_SIZE, N_SUBSET, LR = 32, 2000, 0.02
BETA = 0.0
CUSUM_K = 0.5
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5


def run_one(seed, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    loader = get_loader("cifar10", BATCH_SIZE, N_SUBSET, seed)
    model = cifar_resnet18(10)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=BETA))
    ewma = CalibratedEWMA(warmup_steps=WARMUP, decay=0.10)

    cusum = 0.0
    trace = []
    max_cusum = 0.0
    alert_threshold_cusum = 5.0   # candidate operating threshold, to be tuned properly later

    it = iter(loader)
    for step in range(STEPS):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(loader); xb, yb = next(it)

        # NO attack -- pure benign training
        model.train(); opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()
        opt.step()

        cs = tmon.update(step, list(model.parameters()))
        raw = cs.curvature_score if cs else 0.0
        z, in_wm = ewma.update(raw)
        if not in_wm:
            cusum = max(0.0, cusum + (z - CUSUM_K))
            trace.append((step, z, cusum))
            max_cusum = max(max_cusum, cusum)
            if verbose:
                print(f"    step={step:3d} z={z:.4f} cusum={cusum:.4f}")

    would_alert = max_cusum > alert_threshold_cusum
    return max_cusum, would_alert, trace


def main():
    print(f"Benign-only CIFAR-10/ResNet-18 runs, {SEEDS} seeds, no attack, CUSUM k={CUSUM_K}")
    print("-" * 70)
    max_cusums = []
    n_would_alert = 0
    for seed in range(SEEDS):
        max_c, would_alert, trace = run_one(seed, verbose=(seed == 0))
        max_cusums.append(max_c)
        n_would_alert += int(would_alert)
        print(f"  seed={seed}  max_cusum_reached={max_c:.4f}  would_alert(>5.0)={would_alert}")
    print("-" * 70)
    print(f"Mean max CUSUM (benign): {np.mean(max_cusums):.4f} +/- {np.std(max_cusums):.4f}")
    print(f"Benign runs that would false-alert at threshold 5.0: {n_would_alert}/{SEEDS}")


if __name__ == "__main__":
    main()
