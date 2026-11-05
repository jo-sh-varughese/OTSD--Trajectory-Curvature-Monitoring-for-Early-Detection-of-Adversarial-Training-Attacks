#!/usr/bin/env python3
"""
run_eprocess_realdata.py -- External-validity check for the e-process
retrofit: does the validity--power tradeoff found on the synthetic
SmallCNN benchmark (paper/EValues2026_OTSD.tex Sec. 3-4) hold on real
image data too, or is it a synthetic-benchmark artifact? Reuses
scripts/run_real_data_experiment.py's exact data/model/attack pipeline,
adding the ad hoc detector, single-null e-process, and restart-mixture
e-process side by side on the identical runs.

Usage::

    python scripts/run_eprocess_realdata.py --dataset mnist --attack label_poison --seeds 10
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn

from src.monitor import (TrajectoryMonitor, TrajectoryMonitorConfig,
                          OTSDDetector, DetectorConfig,
                          BettingEProcessDetector, EProcessConfig,
                          RestartingEProcessDetector, RestartConfig)
from src.attacks import (LabelPoisoning, PoisonConfig,
                          GradientInversionSim, GradInvConfig,
                          MaliciousFineTuning, MaliciousFTConfig)
from scripts.run_real_data_experiment import build_real_model, get_loader


def run_one(attack_name: str, seed: int, args) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    NC, S, ATK, WM = 10, args.steps, args.atk_step, args.warmup

    loader = get_loader(args.dataset, args.batch_size, args.n_subset, seed)
    model = build_real_model(args.model, NC)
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
        raise ValueError(f"Unknown attack: {attack_name}")

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3))
    old_det = OTSDDetector(DetectorConfig(warmup_steps=WM, alert_threshold=args.threshold,
                                           confirm_steps=1, fusion_lambda=1.0, ewma_decay=0.10))
    new_det = BettingEProcessDetector(EProcessConfig(warmup_steps=WM))
    restart_det = RestartingEProcessDetector(RestartConfig(
        window=args.restart_window, warmup_steps=args.restart_warmup, n_windows=args.n_windows))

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
        old_det.update(step, cs)
        raw = cs.curvature_score if cs else 0.0
        new_det.update(step, raw)
        restart_det.update(step, raw)

    return dict(
        old_auroc=old_det.compute_auroc(ATK, S),
        new_auroc=new_det.compute_auroc(ATK, S),
        restart_auroc=restart_det.compute_auroc(ATK, S),
    )


def main():
    p = argparse.ArgumentParser(description="E-process external validity on real image data")
    p.add_argument("--dataset", default="mnist", choices=["mnist", "fashion_mnist", "cifar10"])
    p.add_argument("--model", default="small_cnn")
    p.add_argument("--attack", default="label_poison",
                    choices=["label_poison", "grad_inv", "malicious_ft"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--atk-step", type=int, default=15, dest="atk_step")
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--threshold", type=float, default=1.8)
    p.add_argument("--poison-rate", type=float, default=0.50, dest="poison_rate")
    p.add_argument("--batch-size", type=int, default=32, dest="batch_size")
    p.add_argument("--n-subset", type=int, default=2000, dest="n_subset")
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--restart-window", type=int, default=15, dest="restart_window")
    p.add_argument("--restart-warmup", type=int, default=6, dest="restart_warmup")
    p.add_argument("--n-windows", type=int, default=2, dest="n_windows")
    args = p.parse_args()

    print(f"\nE-process real-data check: dataset={args.dataset} attack={args.attack} | "
          f"{args.seeds} seeds | {args.steps} steps")
    print("-" * 70)

    results = []
    for seed in range(args.seeds):
        r = run_one(args.attack, seed, args)
        results.append(r)
        print(f"  seed={seed}  old_AUROC={r['old_auroc']:.3f}  "
              f"new_AUROC={r['new_auroc']:.3f}  restart_AUROC={r['restart_auroc']:.3f}")

    old_a = np.array([r['old_auroc'] for r in results])
    new_a = np.array([r['new_auroc'] for r in results])
    restart_a = np.array([r['restart_auroc'] for r in results])
    print("-" * 70)
    print(f"Old (ad hoc):        {old_a.mean():.3f} +/- {old_a.std():.3f}")
    print(f"New (single e-proc): {new_a.mean():.3f} +/- {new_a.std():.3f}")
    print(f"Restart-mixture:     {restart_a.mean():.3f} +/- {restart_a.std():.3f}")


if __name__ == "__main__":
    main()
