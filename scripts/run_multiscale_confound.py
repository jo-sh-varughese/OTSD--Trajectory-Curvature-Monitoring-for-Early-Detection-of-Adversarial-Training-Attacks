#!/usr/bin/env python3
"""
run_multiscale_confound.py -- Tests whether MultiScaleRestartDetector
(union bound pooled across several window sizes simultaneously) beats
committing to a single window size (scripts/run_restart_confound.py),
on the identical long-horizon confound ablation.

Usage::

    python scripts/run_multiscale_confound.py --seeds 10 --condition constant_lr
    python scripts/run_multiscale_confound.py --seeds 10 --condition lr_warmup_decay
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.monitor import (TrajectoryMonitor, TrajectoryMonitorConfig,
                          MultiScaleRestartDetector, MultiScaleConfig)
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
    cfg = MultiScaleConfig(scales=((15, 5), (30, 8), (60, 10)), total_steps=S)
    det = MultiScaleRestartDetector(cfg)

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
        alarm_05=det.ensemble_alert(0.05) is not None,
        alarm_01=det.ensemble_alert(0.01) is not None,
    )


def main():
    p = argparse.ArgumentParser(description="Multi-scale restart-mixture, long horizon")
    p.add_argument("--condition", default="all", choices=CONDITIONS + ["all"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--change-step", type=int, default=60, dest="change_step")
    p.add_argument("--model", default="small_cnn")
    p.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    p.add_argument("--lr", type=float, default=0.08)
    args = p.parse_args()

    conditions = CONDITIONS if args.condition == "all" else [args.condition]
    print(f"Multi-scale restart-mixture | {args.seeds} seeds | {args.steps} steps | "
          f"scales=(15,30,60)")
    print("=" * 70)

    for cond in conditions:
        a05, a01 = [], []
        for seed in range(args.seeds):
            r = run_one(cond, seed, args)
            a05.append(r["alarm_05"]); a01.append(r["alarm_01"])
        print(f"{cond:20s}  alarm@.05={sum(a05)}/{args.seeds}  alarm@.01={sum(a01)}/{args.seeds}")

    print("=" * 70)


if __name__ == "__main__":
    main()
