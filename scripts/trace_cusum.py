#!/usr/bin/env python3
"""
trace_cusum.py — Hypothesis: the DETECTOR mechanism, not the signal, is
the limiting factor. Every prior attempt (7 so far) still scores each step
independently against an instantaneous z-score threshold. A CUSUM
(cumulative sum) statistic instead accumulates evidence of a persistent
mean shift: S_t = max(0, S_{t-1} + (z_t - k)). Even mildly-elevated,
sub-threshold z-scores that persist (exactly the "absorption" pattern
documented in paper Sec. 8 limitation (2): a detector alerts once at
onset, then the EWMA re-normalizes and z decays but often does not fully
collapse to zero) accumulate rather than being judged and discarded each
step. Uses S_t itself as the AUROC score, in place of the raw z-score.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig
from src.monitor._calibration import CalibratedEWMA
from src.attacks import (LabelPoisoning, PoisonConfig,
                          GradientInversionSim, GradInvConfig,
                          MaliciousFineTuning, MaliciousFTConfig)
from src.eval.baselines import GradNormBaseline, MahalanobisBaseline, GradVarBaseline
from scripts.run_real_data_experiment import cifar_resnet18, get_loader

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ATTACKS = sys.argv[2:] if len(sys.argv) > 2 else ["malicious_ft"]
WARMUP, STEPS, ATK_STEP, THRESHOLD = 6, 30, 15, 1.8
BATCH_SIZE, N_SUBSET, LR = 32, 2000, 0.02
BETA = 0.0
CUSUM_K = 0.5   # slack: only z-score excess above this accumulates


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
    loader = get_loader("cifar10", BATCH_SIZE, N_SUBSET, seed)
    model = cifar_resnet18(10)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    atk = build_attack(attack_name, seed)

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=BETA))
    ewma = CalibratedEWMA(warmup_steps=WARMUP, decay=0.10)

    gn = GradNormBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)
    mh = MahalanobisBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)
    gv = GradVarBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)

    steps_scores = []  # (step, cusum_score)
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
        print(f"\n=== {attack} ({SEEDS} seeds, CUSUM k={CUSUM_K}) ===")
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
