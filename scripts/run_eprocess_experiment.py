#!/usr/bin/env python3
"""
run_eprocess_experiment.py -- Head-to-head comparison of the ad hoc
OTSDDetector (EWMA z-score, |z|>tau for n_conf steps) against
BettingEProcessDetector (anytime-valid e-process), on the exact same
per-step curvature_score stream, same seeds, same synthetic benchmark
protocol as scripts/run_experiment.py. Built for paper/EValues2026_OTSD.tex.

Usage::

    python scripts/run_eprocess_experiment.py --attack label_poison --seeds 10
    python scripts/run_eprocess_experiment.py --attack grad_inv     --seeds 10
    python scripts/run_eprocess_experiment.py --attack malicious_ft --seeds 10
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
                          BettingEProcessDetector, EProcessConfig)
from src.attacks import (LabelPoisoning, PoisonConfig,
                          GradientInversionSim, GradInvConfig,
                          MaliciousFineTuning, MaliciousFTConfig)
from src.models import build_model
from scripts.run_experiment import make_dataset


def run_one(attack_name: str, seed: int, args) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    NC, S, ATK, WM = 10, args.steps, args.atk_step, args.warmup
    loader = DataLoader(make_dataset(NC, 96, 32, seed),
                         args.batch_size, shuffle=True, drop_last=True)
    model = build_model("small_cnn", NC)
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

    lat_alpha05 = new_det.first_crossing(0.05)
    lat_alpha01 = new_det.first_crossing(0.01)
    return dict(
        old_auroc=old_det.compute_auroc(ATK, S),
        old_latency=old_det.compute_detection_latency(ATK),
        new_auroc=new_det.compute_auroc(ATK, S),
        new_latency_a05=(lat_alpha05 - ATK) if lat_alpha05 is not None and lat_alpha05 >= ATK else None,
        new_latency_a01=(lat_alpha01 - ATK) if lat_alpha01 is not None and lat_alpha01 >= ATK else None,
        max_e=new_det.max_e_value(),
    )


def main():
    p = argparse.ArgumentParser(description="OTSDDetector vs. BettingEProcessDetector")
    p.add_argument("--attack", default="label_poison",
                    choices=["label_poison", "grad_inv", "malicious_ft"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--atk-step", type=int, default=20, dest="atk_step")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--threshold", type=float, default=1.8)
    p.add_argument("--poison-rate", type=float, default=0.50, dest="poison_rate")
    p.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    p.add_argument("--lr", type=float, default=0.08)
    args = p.parse_args()

    print(f"\ne-process vs. ad hoc: {args.attack} | {args.seeds} seeds | {args.steps} steps")
    print("-" * 70)

    results = []
    for seed in range(args.seeds):
        r = run_one(args.attack, seed, args)
        results.append(r)
        print(f"  seed={seed}  old_AUROC={r['old_auroc']:.3f} old_lat={r['old_latency']}  "
              f"new_AUROC={r['new_auroc']:.3f} new_lat@.05={r['new_latency_a05']} "
              f"new_lat@.01={r['new_latency_a01']}  max_E={r['max_e']:.2f}")

    old_a = np.array([r['old_auroc'] for r in results])
    new_a = np.array([r['new_auroc'] for r in results])
    print("-" * 70)
    print(f"Old (ad hoc) AUROC:   {old_a.mean():.3f} +/- {old_a.std():.3f}")
    print(f"New (e-process) AUROC: {new_a.mean():.3f} +/- {new_a.std():.3f}")

    old_lat = [r['old_latency'] for r in results if r['old_latency'] is not None]
    new_lat05 = [r['new_latency_a05'] for r in results if r['new_latency_a05'] is not None]
    new_lat01 = [r['new_latency_a01'] for r in results if r['new_latency_a01'] is not None]
    if old_lat:
        print(f"Old latency:          {np.mean(old_lat):.1f} +/- {np.std(old_lat):.1f} steps ({len(old_lat)}/{args.seeds} detected)")
    if new_lat05:
        print(f"New latency (a=.05):  {np.mean(new_lat05):.1f} +/- {np.std(new_lat05):.1f} steps ({len(new_lat05)}/{args.seeds} detected)")
    if new_lat01:
        print(f"New latency (a=.01):  {np.mean(new_lat01):.1f} +/- {np.std(new_lat01):.1f} steps ({len(new_lat01)}/{args.seeds} detected)")

    diff = new_a - old_a
    if len(diff) >= 2 and not np.all(diff == 0):
        stat, pval = wilcoxon(new_a, old_a)
        pooled_sd = np.sqrt((np.var(new_a, ddof=1) + np.var(old_a, ddof=1)) / 2)
        d = float(np.mean(diff) / pooled_sd) if pooled_sd > 0 else float('nan')
        print(f"Paired Wilcoxon (new vs old AUROC): W={stat:.1f} p={pval:.4f} d={d:.2f} "
              f"(new wins {int(np.sum(diff > 0))}/{len(diff)} seeds)")


if __name__ == "__main__":
    main()
