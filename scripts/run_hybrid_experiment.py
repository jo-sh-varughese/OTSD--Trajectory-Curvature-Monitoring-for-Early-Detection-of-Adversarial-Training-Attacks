#!/usr/bin/env python3
"""
run_hybrid_experiment.py — Tests HybridDetector (late z-score fusion of
curvature + gradient-variance) against curvature-only and GradVar-only,
on the same synthetic attacks/seeds as scripts/run_experiment.py, so the
numbers are directly comparable to paper/TAE2026_OTSD.tex Table 2.

Usage::

    python scripts/run_hybrid_experiment.py --attack malicious_ft --seeds 10
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from scipy.stats import wilcoxon

from src.monitor import (TrajectoryMonitor, TrajectoryMonitorConfig,
                          OTSDDetector, DetectorConfig,
                          HybridDetector, HybridDetectorConfig)
from src.attacks import (LabelPoisoning, PoisonConfig,
                          GradientInversionSim, GradInvConfig,
                          MaliciousFineTuning, MaliciousFTConfig)
from src.models import build_model
from src.eval.baselines import GradVarBaseline
from scripts.run_experiment import make_dataset


def run_one(attack_name: str, seed: int, args) -> dict:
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

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3))
    curv_det = OTSDDetector(DetectorConfig(warmup_steps=WM, alert_threshold=args.threshold,
                                            confirm_steps=1, fusion_lambda=1.0, ewma_decay=0.10))
    hybrid_det = HybridDetector(HybridDetectorConfig(warmup_steps=WM, alert_threshold=args.threshold,
                                                       confirm_steps=1, ewma_decay=0.10,
                                                       combine=args.combine))
    gv = GradVarBaseline(warmup=WM, threshold=args.threshold, confirm=1)

    prev_grad = None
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

        gv.update(step, model)
        grads = [p.grad.detach().cpu().view(-1) for p in model.parameters() if p.grad is not None]
        gvec = torch.cat(grads).numpy().astype(np.float32)
        gvar_raw = float(np.mean((gvec - prev_grad) ** 2)) if prev_grad is not None else 0.0
        prev_grad = gvec.copy()

        if isinstance(atk, GradientInversionSim):
            atk.apply_to_gradients(list(model.parameters()), step)
        opt.step()

        cs = tmon.update(step, list(model.parameters()))
        curv_det.update(step, cs)
        hybrid_det.update(step, cs, gvar_raw)

    return dict(
        curv=curv_det.compute_auroc(ATK, S),
        hybrid=hybrid_det.compute_auroc(ATK, S),
        gv=gv.compute_auroc(ATK, S),
    )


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
    p.add_argument("--combine", default="max", choices=["max", "mean"])
    args = p.parse_args()

    print(f"Hybrid detector test | attack={args.attack} | {args.seeds} seeds | combine={args.combine}")
    print("=" * 70)
    results = [run_one(args.attack, seed, args) for seed in range(args.seeds)]
    for seed, r in enumerate(results):
        print(f"  seed={seed}  curv={r['curv']:.3f}  hybrid={r['hybrid']:.3f}  gv={r['gv']:.3f}")

    curv = np.array([r['curv'] for r in results])
    hybrid = np.array([r['hybrid'] for r in results])
    gv = np.array([r['gv'] for r in results])
    print("-" * 70)
    print(f"Curvature-only: {curv.mean():.3f} +/- {curv.std():.3f}")
    print(f"GradVar:        {gv.mean():.3f} +/- {gv.std():.3f}")
    print(f"Hybrid:         {hybrid.mean():.3f} +/- {hybrid.std():.3f}")

    if not np.all(hybrid == gv):
        stat, pval = wilcoxon(hybrid, gv)
        print(f"Hybrid vs GradVar: W={stat:.1f} p={pval:.4f} (hybrid wins {int(np.sum(hybrid>gv))}/{len(hybrid)})")
    if not np.all(hybrid == curv):
        stat, pval = wilcoxon(hybrid, curv)
        print(f"Hybrid vs Curvature: W={stat:.1f} p={pval:.4f} (hybrid wins {int(np.sum(hybrid>curv))}/{len(hybrid)})")


if __name__ == "__main__":
    main()
