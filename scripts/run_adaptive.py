#!/usr/bin/env python3
"""
run_adaptive.py — Adaptive (ramped) label-poisoning attacker vs. OTSD
curvature-only and the Mahalanobis baseline.

This script did not previously exist in the repository even though
README.md documented `python scripts/run_adaptive.py --ramps 50 100 200
--seeds 10` as how to reproduce the adaptive-ramp table, and an earlier
paper draft reported ramp-table numbers inherited from that README text.
This script closes that gap; its output is what the paper's ramp table
now reports, instead of the previously unreproducible numbers.

Usage::

    python scripts/run_adaptive.py --ramps 50 100 200 --seeds 10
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
from src.attacks import make_adaptive_attacker, LabelPoisoning, PoisonConfig
from src.models import build_model
from src.eval.baselines import MahalanobisBaseline, GradVarBaseline
from scripts.run_experiment import make_dataset


def run_one(ramp_steps, seed: int, args) -> dict:
    """ramp_steps=None -> standard (non-adaptive) label poisoning."""
    torch.manual_seed(seed); np.random.seed(seed)
    NC, ATK, WM = 10, args.atk_step, args.warmup
    S = args.atk_step + (ramp_steps or 0) + args.tail_steps

    loader = DataLoader(make_dataset(NC, 96, 32, seed), args.batch_size,
                         shuffle=True, drop_last=True)
    model = build_model(args.model, NC)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    if ramp_steps is None:
        atk = LabelPoisoning(PoisonConfig(poison_rate=args.poison_rate,
                                           attack_start_step=ATK, num_classes=NC, seed=seed))
    else:
        atk = make_adaptive_attacker(ramp_steps, poison_rate=args.poison_rate,
                                      attack_start_step=ATK, num_classes=NC, seed=seed)

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3))
    det = OTSDDetector(DetectorConfig(warmup_steps=WM, alert_threshold=args.threshold,
                                       confirm_steps=1, fusion_lambda=1.0, ewma_decay=0.10))
    mh = MahalanobisBaseline(warmup=WM, threshold=args.threshold, confirm=1)
    gv = GradVarBaseline(warmup=WM, threshold=args.threshold, confirm=1)

    it = iter(loader)
    for step in range(S):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(loader); xb, yb = next(it)

        yb = atk.apply(yb, step)

        model.train(); opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()
        mh.update(step, model)
        gv.update(step, model)
        opt.step()

        cs = tmon.update(step, list(model.parameters()))
        det.update(step, cs)

    return dict(
        otsd=det.compute_auroc(ATK, S),
        mh=mh.compute_auroc(ATK, S),
        gv=gv.compute_auroc(ATK, S),
        total_steps=S,
    )


def main():
    p = argparse.ArgumentParser(description="OTSD adaptive (ramped) attacker sweep")
    p.add_argument("--ramps", type=int, nargs="+", default=[50, 100, 200])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--atk-step", type=int, default=20, dest="atk_step")
    p.add_argument("--tail-steps", type=int, default=20, dest="tail_steps",
                    help="steps to run after the ramp completes, so AUROC has post-ramp signal")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--threshold", type=float, default=1.8)
    p.add_argument("--poison-rate", type=float, default=0.50, dest="poison_rate")
    p.add_argument("--model", default="small_cnn")
    p.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    p.add_argument("--lr", type=float, default=0.08)
    args = p.parse_args()

    print(f"OTSD Adaptive Ramp Sweep | {args.seeds} seeds | ramps={args.ramps}")
    print("=" * 70)

    conditions = [("standard", None)] + [(f"{r}-step ramp", r) for r in args.ramps]
    summary = {}
    for label, ramp in conditions:
        otsd_vals, mh_vals, gv_vals = [], [], []
        for seed in range(args.seeds):
            r = run_one(ramp, seed, args)
            if r["otsd"] == r["otsd"]:
                otsd_vals.append(r["otsd"])
            if r["mh"] == r["mh"]:
                mh_vals.append(r["mh"])
            if r["gv"] == r["gv"]:
                gv_vals.append(r["gv"])
        summary[label] = (np.mean(otsd_vals), np.mean(mh_vals), np.mean(gv_vals))
        print(f"{label:14s}  OTSD={np.mean(otsd_vals):.3f}  Mahalanobis={np.mean(mh_vals):.3f}  "
              f"GradVar={np.mean(gv_vals):.3f}  delta_vs_MH={np.mean(otsd_vals) - np.mean(mh_vals):+.3f}  "
              f"delta_vs_GV={np.mean(otsd_vals) - np.mean(gv_vals):+.3f}  (n={len(otsd_vals)})")

    print("=" * 70)


if __name__ == "__main__":
    main()
