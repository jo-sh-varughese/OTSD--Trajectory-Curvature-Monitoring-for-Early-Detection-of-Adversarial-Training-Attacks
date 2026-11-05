#!/usr/bin/env python3
"""
trace_whitened.py — Diagnostic: print the actual per-step raw
curvature_score / z-score trace for WhitenedTrajectoryMonitor on CIFAR-10
malicious_ft, seed 0. Written because the AUROC came out suspiciously
identical across seeds (0.200, then 0.133) after two rounds of blind
patching -- need to see the real failure mode, not guess a third.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn

from src.monitor.trajectory_whitened import WhitenedTrajectoryMonitor
from src.monitor import TrajectoryMonitorConfig, OTSDDetector, DetectorConfig
from src.attacks import MaliciousFineTuning, MaliciousFTConfig
from scripts.run_real_data_experiment import cifar_resnet18, get_loader

WARMUP, STEPS, ATK_STEP, THRESHOLD = 6, 30, 15, 1.8
BATCH_SIZE, N_SUBSET, LR = 32, 2000, 0.02
seed = 0

torch.manual_seed(seed); np.random.seed(seed)
NC = 10
loader = get_loader("cifar10", BATCH_SIZE, N_SUBSET, seed)
model = cifar_resnet18(NC)
opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
crit = nn.CrossEntropyLoss()
atk = MaliciousFineTuning(MaliciousFTConfig(attack_start_step=ATK_STEP, perturbation_scale=0.06,
                                              relabel_rate=0.60, num_classes=NC, seed=seed))

wmon = WhitenedTrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3),
                                  whiten_warmup=3)
wdet = OTSDDetector(DetectorConfig(warmup_steps=WARMUP, alert_threshold=THRESHOLD, confirm_steps=1))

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

    params = list(model.parameters())
    ws = wmon.update(step, params)
    z_str = "None"
    if ws is not None:
        alerted = wdet.update(step, ws)
        hist = wdet.get_history()
        last = hist[-1]
        z_str = f"z={last.normalized_score:.4f} in_wm={last.in_warmup} alerted={alerted}"
        print(f"step={step:3d}  loss={loss.item():7.3f}  kappa={ws.curvature:9.4g}  "
              f"S={ws.smoothness:7.4f}  div={ws.divergence:7.4f}  "
              f"raw_score={ws.curvature_score:9.4g}  {z_str}")
    else:
        print(f"step={step:3d}  loss={loss.item():7.3f}  (wmon still warming up)")

print("\nFinal AUROC:", wdet.compute_auroc(ATK_STEP, STEPS))
