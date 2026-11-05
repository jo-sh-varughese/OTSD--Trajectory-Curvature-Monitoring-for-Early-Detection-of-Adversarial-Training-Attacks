#!/usr/bin/env python3
"""
trace_cusum_smallcnn.py — Trace CUSUM's actual per-step trajectory on an
attacked SmallCNN run, to check the margin above the ~9.7 benign-only
ceiling found by cusum_smallcnn_fpr.py.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig
from src.monitor._calibration import CalibratedEWMA
from src.attacks import LabelPoisoning, PoisonConfig
from src.models import build_model
from scripts.run_experiment import make_dataset

WARMUP, STEPS, ATK_STEP, THRESHOLD, LR = 8, 35, 20, 1.8, 0.08
BETA = 0.0
CUSUM_K = 0.5
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0

torch.manual_seed(seed); np.random.seed(seed)
loader = DataLoader(make_dataset(10, 96, 32, seed), 16, shuffle=True, drop_last=True)
model = build_model("small_cnn", 10)
opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
crit = nn.CrossEntropyLoss()
atk = LabelPoisoning(PoisonConfig(poison_rate=0.50, attack_start_step=ATK_STEP, num_classes=10, seed=seed))

tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=BETA))
ewma = CalibratedEWMA(warmup_steps=WARMUP, decay=0.10)
cusum = 0.0

it = iter(loader)
for step in range(STEPS):
    try:
        xb, yb = next(it)
    except StopIteration:
        it = iter(loader); xb, yb = next(it)

    yb = atk.apply(yb, step)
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
        print(f"step={step:3d}  raw_score={raw:9.4g}  z={z:.4f}  in_wm={in_wm}  cusum={cusum:.4f}{marker}")
    else:
        print(f"step={step:3d}  (warming up)")
