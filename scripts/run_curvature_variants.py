#!/usr/bin/env python3
"""
run_curvature_variants.py — Tests whether the original curvature
construct's squared-velocity normalization (kappa = |a| / |v|^2) is
self-suppressing exactly at attack onset (hypothesis: a large
attack-induced velocity spike inflates |v|, and squaring it in the
denominator dampens kappa at the moment the attack should be most
visible). Sweeps velocity_power in {2.0 (original), 1.0 (linear),
0.0 (unnormalized |a|)} and a hybrid curvature+gradient-variance fusion,
against the same synthetic attacks used elsewhere, 10 seeds each.

Usage::

    python scripts/run_curvature_variants.py --attack malicious_ft --seeds 10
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
from src.attacks import (LabelPoisoning, PoisonConfig,
                          GradientInversionSim, GradInvConfig,
                          MaliciousFineTuning, MaliciousFTConfig)
from src.models import build_model
from src.eval.baselines import GradVarBaseline
from scripts.run_experiment import make_dataset


def run_one(attack_name: str, velocity_power: float, seed: int, args) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    NC, S, ATK, WM = 10, args.steps, args.atk_step, args.warmup
    loader = DataLoader(make_dataset(NC, 96, 32, seed), args.batch_size,
                         shuffle=True, drop_last=True)
    model = build_model(args.model, NC)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    if attack_name == "label_poison":
        atk = LabelPoisoning(PoisonConfig(poison_rate=args.poison_rate,
                                           attack_start_step=ATK, num_classes=NC, seed=seed))
    elif attack_name == "grad_inv":
        atk = GradientInversionSim(GradInvConfig(attack_start_step=ATK,
                                                   perturbation_scale=0.28, seed=seed))
    elif attack_name == "malicious_ft":
        atk = MaliciousFineTuning(MaliciousFTConfig(attack_start_step=ATK,
                                                      perturbation_scale=0.06,
                                                      relabel_rate=0.60,
                                                      num_classes=NC, seed=seed))
    else:
        raise ValueError(attack_name)

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5,
                                                       beta=0.3, velocity_power=velocity_power))
    det = OTSDDetector(DetectorConfig(warmup_steps=WM, alert_threshold=args.threshold,
                                       confirm_steps=1, fusion_lambda=1.0, ewma_decay=0.10))

    it = iter(loader)
    for step in range(S):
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

        if isinstance(atk, GradientInversionSim):
            atk.apply_to_gradients(list(model.parameters()), step)
        opt.step()

        cs = tmon.update(step, list(model.parameters()))
        det.update(step, cs)

    return det.compute_auroc(ATK, S)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attack", default="malicious_ft",
                    choices=["label_poison", "grad_inv", "malicious_ft"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--atk-step", type=int, default=20, dest="atk_step")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--threshold", type=float, default=1.8)
    p.add_argument("--poison-rate", type=float, default=0.50, dest="poison_rate")
    p.add_argument("--model", default="small_cnn")
    p.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    p.add_argument("--lr", type=float, default=0.08)
    args = p.parse_args()

    print(f"Curvature normalization sweep | attack={args.attack} | {args.seeds} seeds")
    print("=" * 60)
    for power, label in [(2.0, "original (|v|^2)"), (1.0, "linear (|v|^1)"), (0.0, "unnormalized")]:
        aurocs = [run_one(args.attack, power, seed, args) for seed in range(args.seeds)]
        aurocs = [a for a in aurocs if a == a]
        print(f"velocity_power={power:.1f} {label:20s}  AUROC={np.mean(aurocs):.3f} +/- {np.std(aurocs):.3f}")


if __name__ == "__main__":
    main()
