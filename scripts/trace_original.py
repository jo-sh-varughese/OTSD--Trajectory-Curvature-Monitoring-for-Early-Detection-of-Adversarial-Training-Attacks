#!/usr/bin/env python3
"""
trace_original.py — Same diagnostic as trace_whitened.py but for the
ORIGINAL (unfiltered, unwhitened) TrajectoryMonitor, to check whether
persistent pre-attack divergence elevation at ResNet-18 scale is a
whitening artifact or a property of the raw signal itself.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig, OTSDDetector, DetectorConfig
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

BETA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=BETA))
det = OTSDDetector(DetectorConfig(warmup_steps=WARMUP, alert_threshold=THRESHOLD, confirm_steps=1))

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
    if cs is not None:
        det.update(step, cs)
        hist = det.get_history()
        last = hist[-1]
        print(f"step={step:3d}  loss={loss.item():7.3f}  kappa={cs.curvature:9.4g}  "
              f"S={cs.smoothness:7.4f}  div={cs.divergence:7.4f}  "
              f"raw_score={cs.curvature_score:9.4g}  z={last.normalized_score:.4f} "
              f"in_wm={last.in_warmup} alerted={last.alerted}")
    else:
        print(f"step={step:3d}  loss={loss.item():7.3f}  (tmon still warming up)")

print("\nFinal AUROC:", det.compute_auroc(ATK_STEP, STEPS))
