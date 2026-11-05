#!/usr/bin/env python3
"""trace_cusum_mft.py — Direct CUSUM trace on attacked CIFAR-10 malicious_ft,
to confirm the margin above the ~1.19 benign-only ceiling found earlier."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig
from src.monitor._calibration import CalibratedEWMA
from src.attacks import MaliciousFineTuning, MaliciousFTConfig
from scripts.run_real_data_experiment import cifar_resnet18, get_loader

WARMUP, STEPS, ATK_STEP, THRESHOLD = 6, 30, 15, 1.8
BATCH_SIZE, N_SUBSET, LR = 32, 2000, 0.02
BETA = 0.0
CUSUM_K = 0.5
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1

torch.manual_seed(seed); np.random.seed(seed)
loader = get_loader("cifar10", BATCH_SIZE, N_SUBSET, seed)
model = cifar_resnet18(10)
opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
crit = nn.CrossEntropyLoss()
atk = MaliciousFineTuning(MaliciousFTConfig(attack_start_step=ATK_STEP, perturbation_scale=0.06,
                                              relabel_rate=0.60, num_classes=10, seed=seed))

tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=BETA))
ewma = CalibratedEWMA(warmup_steps=WARMUP, decay=0.10)
cusum = 0.0

it = iter(loader)
for step in range(STEPS):
    try:
        xb, yb = next(it)
    except StopIteration:
        it = iter(loader); xb, yb = next(it)
    atk.activate(step, model)
    yb = atk.apply_relabeling(yb, step)
    model.train(); opt.zero_grad()
    loss = crit(model(xb), yb)
    loss.backward()
    opt.step()

    cs = tmon.update(step, list(model.parameters()))
    raw = cs.curvature_score if cs else None
    if raw is not None:
        z, in_wm = ewma.update(raw)
        if not in_wm:
            cusum = max(0.0, cusum + (z - CUSUM_K))
        marker = " <== ATTACK ON" if step == ATK_STEP else ""
        print(f"step={step:3d}  z={z:.4f}  in_wm={in_wm}  cusum={cusum:.4f}{marker}")
    else:
        print(f"step={step:3d}  (warming up)")
