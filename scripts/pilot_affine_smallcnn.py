#!/usr/bin/env python3
"""
pilot_affine_smallcnn.py — Sanity check: does param_filter="affine" (see
src/monitor/trajectory.py) regress the SmallCNN/synthetic-benchmark result
where curvature-only (all params) already wins? Exploratory, low seed
count -- run before deciding whether "affine" becomes a scale-conditional
recommendation or something to validate further.
"""
import sys, os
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
from src.eval.baselines import GradNormBaseline, MahalanobisBaseline, GradVarBaseline
from scripts.run_experiment import make_dataset

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
ATTACKS = sys.argv[2:] if len(sys.argv) > 2 else ["label_poison", "malicious_ft", "grad_inv"]
WARMUP, STEPS, ATK_STEP, THRESHOLD, LR = 8, 35, 20, 1.8, 0.08


def run_one(attack_name, seed, param_filter):
    torch.manual_seed(seed); np.random.seed(seed)
    NC = 10
    loader = DataLoader(make_dataset(NC, 96, 32, seed), 16, shuffle=True, drop_last=True)
    model = build_model("small_cnn", NC)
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

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3,
                                                       param_filter=param_filter))
    det = OTSDDetector(DetectorConfig(warmup_steps=WARMUP, alert_threshold=THRESHOLD, confirm_steps=1))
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

        cs = tmon.update(step, list(model.parameters()))
        det.update(step, cs)

    return dict(
        otsd=det.compute_auroc(ATK_STEP, STEPS),
        gn=gn.compute_auroc(ATK_STEP, STEPS),
        mh=mh.compute_auroc(ATK_STEP, STEPS),
        gv=gv.compute_auroc(ATK_STEP, STEPS),
    )


def main():
    for attack in ATTACKS:
        print(f"\n=== {attack} ({SEEDS} seeds, SmallCNN) ===")
        for pf in [None, "affine"]:
            rows = [run_one(attack, s, pf) for s in range(SEEDS)]
            label = pf or "all-params (original)"
            print(f"  {label:22s}  OTSD={np.mean([r['otsd'] for r in rows]):.3f}  "
                  f"GN={np.mean([r['gn'] for r in rows]):.3f}  "
                  f"MH={np.mean([r['mh'] for r in rows]):.3f}  "
                  f"GV={np.mean([r['gv'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
