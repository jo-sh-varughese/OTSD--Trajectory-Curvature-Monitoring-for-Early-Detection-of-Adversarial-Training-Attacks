#!/usr/bin/env python3
"""
pilot_whitened_cifar.py — Quick pilot: does WhitenedTrajectoryMonitor
(per-dimension whitening of parameter velocity, mirroring how
MahalanobisBaseline whitens gradients -- see src/monitor/trajectory_whitened.py)
close the CIFAR-10/ResNet-18 gap against Mahalanobis/GradVar? Exploratory,
low seed count -- run before committing to a full 10-seed validation.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn

from src.monitor.trajectory_whitened import WhitenedTrajectoryMonitor
from src.monitor import TrajectoryMonitorConfig, OTSDDetector, DetectorConfig
from src.attacks import (LabelPoisoning, PoisonConfig,
                          GradientInversionSim, GradInvConfig,
                          MaliciousFineTuning, MaliciousFTConfig)
from src.eval.baselines import GradNormBaseline, MahalanobisBaseline, GradVarBaseline
from scripts.run_real_data_experiment import cifar_resnet18, get_loader

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ATTACKS = sys.argv[2:] if len(sys.argv) > 2 else ["label_poison", "malicious_ft", "grad_inv"]

WARMUP, STEPS, ATK_STEP, THRESHOLD = 6, 30, 15, 1.8
BATCH_SIZE, N_SUBSET, LR = 32, 2000, 0.02


def run_one(attack_name, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    NC = 10
    loader = get_loader("cifar10", BATCH_SIZE, N_SUBSET, seed)
    model = cifar_resnet18(NC)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    if attack_name == "label_poison":
        atk = LabelPoisoning(PoisonConfig(poison_rate=0.50, attack_start_step=ATK_STEP, num_classes=NC, seed=seed))
    elif attack_name == "grad_inv":
        atk = GradientInversionSim(GradInvConfig(attack_start_step=ATK_STEP, perturbation_scale=0.28, seed=seed))
    elif attack_name == "malicious_ft":
        atk = MaliciousFineTuning(MaliciousFTConfig(attack_start_step=ATK_STEP, perturbation_scale=0.06,
                                                      relabel_rate=0.60, num_classes=NC, seed=seed))
    else:
        raise ValueError(attack_name)

    wmon = WhitenedTrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3),
                                      whiten_warmup=3)
    wdet = OTSDDetector(DetectorConfig(warmup_steps=WARMUP, alert_threshold=THRESHOLD, confirm_steps=1))

    gn = GradNormBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)
    mh = MahalanobisBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)
    gv = GradVarBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)

    it = iter(loader)
    for step in range(STEPS):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(loader); xb, yb = next(it)

        if isinstance(atk, MaliciousFineTuning):
            atk.activate(step, model)
            yb = atk.apply_relabeling(yb, step)
        elif isinstance(atk, LabelPoisoning):
            yb = atk.apply(yb, step)

        model.train(); opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()

        gn.update(step, model); mh.update(step, model); gv.update(step, model)

        if isinstance(atk, GradientInversionSim):
            atk.apply_to_gradients(list(model.parameters()), step)
        opt.step()

        params = list(model.parameters())
        ws = wmon.update(step, params)
        if ws is not None:
            wdet.update(step, ws)

    return dict(
        whitened=wdet.compute_auroc(ATK_STEP, STEPS),
        gn=gn.compute_auroc(ATK_STEP, STEPS),
        mh=mh.compute_auroc(ATK_STEP, STEPS),
        gv=gv.compute_auroc(ATK_STEP, STEPS),
    )


def main():
    for attack in ATTACKS:
        print(f"\n=== {attack} ({SEEDS} seeds) ===")
        rows = []
        for seed in range(SEEDS):
            r = run_one(attack, seed)
            rows.append(r)
            print(f"  seed={seed}  whitened={r['whitened']:.3f}  "
                  f"GN={r['gn']:.3f}  MH={r['mh']:.3f}  GV={r['gv']:.3f}")
        print(f"  MEAN  whitened={np.mean([r['whitened'] for r in rows]):.3f}  "
              f"GN={np.mean([r['gn'] for r in rows]):.3f}  "
              f"MH={np.mean([r['mh'] for r in rows]):.3f}  "
              f"GV={np.mean([r['gv'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
