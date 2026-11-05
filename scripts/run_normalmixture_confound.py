#!/usr/bin/env python3
"""
run_normalmixture_confound.py -- Tests NormalMixtureEProcessDetector (a
finely-discretized, non-uniformly-weighted quadrature mixture over the
betting fraction, approximating a continuous Howard-et-al-style
normal-mixture prior, applied to the same bounded Y_t used throughout)
on the same long-horizon confound ablation used everywhere else in
paper/EValues2026_OTSD.tex.

Usage::

    python scripts/run_normalmixture_confound.py --seeds 10 --condition constant_lr --drift-coefficient 0.0
    python scripts/run_normalmixture_confound.py --seeds 10 --condition lr_warmup_decay --drift-coefficient 0.02
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.monitor import (TrajectoryMonitor, TrajectoryMonitorConfig,
                          NormalMixtureEProcessDetector, NormalMixtureConfig)
from src.models import build_model
from scripts.run_confound_ablation import make_dataset, CONDITIONS


def run_one(condition: str, seed: int, args) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    NC, S, CHG = 10, args.steps, args.change_step

    loader_a = DataLoader(make_dataset(NC, 96, 32, seed, class_offset=0.0),
                           args.batch_size, shuffle=True, drop_last=True)
    loader_b = DataLoader(make_dataset(NC, 96, 32, seed, class_offset=0.35),
                           args.batch_size, shuffle=True, drop_last=True)

    model = build_model(args.model, NC)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3))
    det = NormalMixtureEProcessDetector(NormalMixtureConfig(
        warmup_steps=args.warmup, drift_coefficient=args.drift_coefficient))

    it_a, it_b = iter(loader_a), iter(loader_b)

    def base_lr_at(step):
        if condition != "lr_warmup_decay":
            return args.lr
        warmup_len = 10
        if step < warmup_len:
            return args.lr * (step + 1) / warmup_len
        t = (step - warmup_len) / max(1, S - warmup_len)
        return args.lr * 0.5 * (1 + np.cos(np.pi * t))

    for step in range(S):
        use_b = condition == "curriculum_shift" and step >= CHG
        it = it_b if use_b else it_a
        try:
            xb, yb = next(it)
        except StopIteration:
            if use_b:
                it_b = iter(loader_b); it = it_b
            else:
                it_a = iter(loader_a); it = it_a
            xb, yb = next(it)

        for g in opt.param_groups:
            g["lr"] = base_lr_at(step)

        model.train(); opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()
        opt.step()

        cs = tmon.update(step, list(model.parameters()))
        raw = cs.curvature_score if cs else 0.0
        det.update(step, raw)

    return dict(
        alarm_05=det.first_crossing(0.05) is not None,
        alarm_01=det.first_crossing(0.01) is not None,
        max_e=max((s.e_value for s in det.get_history() if not s.in_warmup), default=float('nan')),
    )


def main():
    p = argparse.ArgumentParser(description="Normal-mixture (fine quadrature) e-process, long horizon")
    p.add_argument("--condition", default="all", choices=CONDITIONS + ["all"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--change-step", type=int, default=60, dest="change_step")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--drift-coefficient", type=float, default=0.0, dest="drift_coefficient")
    p.add_argument("--model", default="small_cnn")
    p.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    p.add_argument("--lr", type=float, default=0.08)
    args = p.parse_args()

    conditions = CONDITIONS if args.condition == "all" else [args.condition]
    print(f"Normal-mixture (quadrature) e-process | {args.seeds} seeds | {args.steps} steps | "
          f"drift_coefficient={args.drift_coefficient}")
    print("=" * 70)

    for cond in conditions:
        a05, a01, maxes = [], [], []
        for seed in range(args.seeds):
            r = run_one(cond, seed, args)
            a05.append(r["alarm_05"]); a01.append(r["alarm_01"]); maxes.append(r["max_e"])
        log_maxes = [math.log(m) if m > 0 else float('-inf') for m in maxes]
        print(f"{cond:20s}  alarm@.05={sum(a05)}/{args.seeds}  alarm@.01={sum(a01)}/{args.seeds}  "
              f"logE_max(mean)={np.mean(log_maxes):.2f}")

    print("=" * 70)


if __name__ == "__main__":
    main()
