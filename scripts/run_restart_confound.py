#!/usr/bin/env python3
"""
run_restart_confound.py -- Tests whether RestartingEProcessDetector
actually fixes the long-horizon false-alarm blowup found in
scripts/run_eprocess_confound.py (BettingEProcessDetector false-alarming
in 7-8/10 seeds under a completely benign, unscheduled control at a
150-step horizon). Runs BettingEProcessDetector (single window) and
RestartingEProcessDetector (union-bound mixture over pre-declared
windows) side by side on the identical runs, same long-horizon protocol.

Usage::

    python scripts/run_restart_confound.py --seeds 10 --condition constant_lr
    python scripts/run_restart_confound.py --seeds 10 --condition lr_warmup_decay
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
                          BettingEProcessDetector, EProcessConfig,
                          RestartingEProcessDetector, RestartConfig)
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
    single_det = BettingEProcessDetector(EProcessConfig(warmup_steps=args.single_warmup))
    restart_det = RestartingEProcessDetector(RestartConfig(
        window=args.window, warmup_steps=args.restart_warmup, n_windows=args.n_windows))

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

        if condition == "grad_clip_onset" and step >= CHG:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        opt.step()

        cs = tmon.update(step, list(model.parameters()))
        raw = cs.curvature_score if cs else 0.0
        single_det.update(step, raw)
        restart_det.update(step, raw)

    single_alarm_05 = single_det.first_crossing(0.05) is not None
    single_alarm_01 = single_det.first_crossing(0.01) is not None
    restart_alarm_05 = restart_det.ensemble_alert(0.05) is not None
    restart_alarm_01 = restart_det.ensemble_alert(0.01) is not None

    return dict(single_a05=single_alarm_05, single_a01=single_alarm_01,
                restart_a05=restart_alarm_05, restart_a01=restart_alarm_01)


def main():
    p = argparse.ArgumentParser(description="Single-window vs. restart-mixture e-process, long horizon")
    p.add_argument("--condition", default="all", choices=CONDITIONS + ["all"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--change-step", type=int, default=60, dest="change_step")
    p.add_argument("--single-warmup", type=int, default=30, dest="single_warmup")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--restart-warmup", type=int, default=8, dest="restart_warmup")
    p.add_argument("--n-windows", type=int, default=5, dest="n_windows")
    p.add_argument("--model", default="small_cnn")
    p.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    p.add_argument("--lr", type=float, default=0.08)
    args = p.parse_args()

    conditions = CONDITIONS if args.condition == "all" else [args.condition]
    print(f"Single-window vs. restart-mixture | {args.seeds} seeds | {args.steps} steps | "
          f"window={args.window} n_windows={args.n_windows}")
    print("=" * 90)

    for cond in conditions:
        s05, s01, r05, r01 = [], [], [], []
        for seed in range(args.seeds):
            r = run_one(cond, seed, args)
            s05.append(r["single_a05"]); s01.append(r["single_a01"])
            r05.append(r["restart_a05"]); r01.append(r["restart_a01"])
        print(f"{cond:20s}  single@.05={sum(s05)}/{args.seeds} single@.01={sum(s01)}/{args.seeds}  |  "
              f"restart@.05={sum(r05)}/{args.seeds} restart@.01={sum(r01)}/{args.seeds}")

    print("=" * 90)


if __name__ == "__main__":
    main()
