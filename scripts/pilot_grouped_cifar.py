#!/usr/bin/env python3
"""
pilot_grouped_cifar.py — Quick, small-seed pilot: does GroupedOTSDDetector
(shape-grouped curvature, see src/monitor/trajectory_grouped.py) close any
of the CIFAR-10/ResNet-18 gap against Mahalanobis/GradVar found in
paper/TAE2026_OTSD.tex Sec. 8, limitation (1)? Not a headline script --
exploratory, low seed count, run before committing to a full 10-seed test.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn

from src.monitor.trajectory_grouped import GroupedTrajectoryMonitor
from src.monitor.detector_grouped import GroupedOTSDDetector, GroupedDetectorConfig
from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig, OTSDDetector, DetectorConfig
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

    gtmon = GroupedTrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3))
    gdet = GroupedOTSDDetector(GroupedDetectorConfig(warmup_steps=WARMUP, alert_threshold=THRESHOLD, confirm_steps=1))

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3))
    det = OTSDDetector(DetectorConfig(warmup_steps=WARMUP, alert_threshold=THRESHOLD, confirm_steps=1, fusion_lambda=1.0))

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
        cs = tmon.update(step, params)
        det.update(step, cs)

        gcs = gtmon.update(step, params)
        gdet.update(step, gcs)

    from sklearn.metrics import roc_auc_score

    def group_auroc(group_name):
        post = [s for s in gdet.get_history() if not s.in_warmup]
        if len(post) < 2:
            return float('nan')
        scores = [s.normalized_scores[group_name] for s in post]
        labels = [1 if s.step >= ATK_STEP else 0 for s in post]
        if len(set(labels)) < 2:
            return float('nan')
        try:
            return float(roc_auc_score(labels, scores))
        except Exception:
            return float('nan')

    return dict(
        grouped=gdet.compute_auroc(ATK_STEP, STEPS),
        weight_only=group_auroc("weight"),
        affine_only=group_auroc("affine"),
        orig=det.compute_auroc(ATK_STEP, STEPS),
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
            print(f"  seed={seed}  grouped={r['grouped']:.3f}  wOnly={r['weight_only']:.3f}  "
                  f"aOnly={r['affine_only']:.3f}  orig={r['orig']:.3f}  "
                  f"GN={r['gn']:.3f}  MH={r['mh']:.3f}  GV={r['gv']:.3f}")
        print(f"  MEAN  grouped={np.mean([r['grouped'] for r in rows]):.3f}  "
              f"wOnly={np.nanmean([r['weight_only'] for r in rows]):.3f}  "
              f"aOnly={np.nanmean([r['affine_only'] for r in rows]):.3f}  "
              f"orig={np.mean([r['orig'] for r in rows]):.3f}  "
              f"GN={np.mean([r['gn'] for r in rows]):.3f}  "
              f"MH={np.mean([r['mh'] for r in rows]):.3f}  "
              f"GV={np.mean([r['gv'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
