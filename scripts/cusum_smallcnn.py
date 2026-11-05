#!/usr/bin/env python3
"""
cusum_smallcnn.py — SmallCNN regression check: does CUSUM (curvature
beta=0 + cumulative-sum detector, see scripts/trace_cusum.py) help, hurt,
or leave unchanged the scale where curvature-only already wins outright
(synthetic benchmarks, SmallCNN, matching scripts/run_experiment.py's
exact protocol: steps=35, atk_step=20, warmup=8, lr=0.08)?
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig
from src.monitor._calibration import CalibratedEWMA
from src.attacks import (LabelPoisoning, PoisonConfig,
                          GradientInversionSim, GradInvConfig,
                          MaliciousFineTuning, MaliciousFTConfig)
from src.eval.baselines import GradNormBaseline, MahalanobisBaseline, GradVarBaseline
from src.models import build_model
from scripts.run_experiment import make_dataset

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
ATTACKS = sys.argv[2:] if len(sys.argv) > 2 else ["label_poison", "malicious_ft", "grad_inv"]
WARMUP, STEPS, ATK_STEP, THRESHOLD, LR = 8, 35, 20, 1.8, 0.08
BETA = 0.0
CUSUM_K = 0.5


def build_attack(name, seed):
    if name == "label_poison":
        return LabelPoisoning(PoisonConfig(poison_rate=0.50, attack_start_step=ATK_STEP, num_classes=10, seed=seed))
    if name == "grad_inv":
        return GradientInversionSim(GradInvConfig(attack_start_step=ATK_STEP, perturbation_scale=0.28, seed=seed))
    if name == "malicious_ft":
        return MaliciousFineTuning(MaliciousFTConfig(attack_start_step=ATK_STEP, perturbation_scale=0.06,
                                                        relabel_rate=0.60, num_classes=10, seed=seed))
    raise ValueError(name)


def run_one(attack_name, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    loader = DataLoader(make_dataset(10, 96, 32, seed), 16, shuffle=True, drop_last=True)
    model = build_model("small_cnn", 10)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    atk = build_attack(attack_name, seed)

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=BETA))
    ewma = CalibratedEWMA(warmup_steps=WARMUP, decay=0.10)

    gn = GradNormBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)
    mh = MahalanobisBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)
    gv = GradVarBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)

    steps_scores = []
    cusum = 0.0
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

        cs = tmon.update(step, list(model.parameters()))
        raw = cs.curvature_score if cs else 0.0
        z, in_wm = ewma.update(raw)
        if not in_wm:
            cusum = max(0.0, cusum + (z - CUSUM_K))
            steps_scores.append((step, cusum))

    from sklearn.metrics import roc_auc_score
    labels = [1 if s >= ATK_STEP else 0 for s, _ in steps_scores]
    scores = [c for _, c in steps_scores]
    auroc = float('nan')
    if len(set(labels)) >= 2:
        try:
            auroc = float(roc_auc_score(labels, scores))
        except Exception:
            pass

    return dict(
        cusum=auroc,
        gn=gn.compute_auroc(ATK_STEP, STEPS),
        mh=mh.compute_auroc(ATK_STEP, STEPS),
        gv=gv.compute_auroc(ATK_STEP, STEPS),
    )


def main():
    for attack in ATTACKS:
        print(f"\n=== {attack} ({SEEDS} seeds, SmallCNN, CUSUM k={CUSUM_K}) ===")
        rows = []
        for seed in range(SEEDS):
            r = run_one(attack, seed)
            rows.append(r)
            print(f"  seed={seed}  cusum={r['cusum']:.3f}  "
                  f"GN={r['gn']:.3f}  MH={r['mh']:.3f}  GV={r['gv']:.3f}")
        print(f"  MEAN  cusum={np.nanmean([r['cusum'] for r in rows]):.3f}  "
              f"GN={np.mean([r['gn'] for r in rows]):.3f}  "
              f"MH={np.mean([r['mh'] for r in rows]):.3f}  "
              f"GV={np.mean([r['gv'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
