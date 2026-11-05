#!/usr/bin/env python3
"""
run_confound_ablation.py — Tests the central causal-validity threat named in
paper/TAE2026_OTSD.tex Sec.2: does OTSD false-alarm on *benign* non-stationarity
that looks geometrically similar to an attack (LR schedule changes, curriculum
/ data-distribution shifts, gradient-clipping onset) even though no attack is
present?

For each condition we run purely benign training (no attack module involved)
and introduce a legitimate schedule/distribution change at `--change-step`.
We then report:
  - overall FPR at the recommended threshold (tau=1.8), computed the same way
    as the attack experiments (post-warmup steps, alert rate)
  - "changepoint alarm rate": fraction of seeds that raise >=1 alert within
    +/- `--window` steps of the change, i.e. does the detector mistake a
    benign schedule change for an attack onset

Usage::

    python scripts/run_confound_ablation.py --seeds 10
    python scripts/run_confound_ablation.py --seeds 10 --condition lr_warmup_decay
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig, OTSDDetector, DetectorConfig
from src.models import build_model


def make_dataset(nc=10, n_per=96, sz=32, seed=0, class_offset=0):
    torch.manual_seed(seed)
    xs, ys = [], []
    for c in range(nc):
        # class_offset shifts the *feature* means for a curriculum/distribution
        # shift condition without touching labels (no label corruption at all).
        mu = torch.randn(3, sz, sz) * 0.5 + class_offset
        xs.append(mu.unsqueeze(0).expand(n_per, -1, -1, -1) +
                  torch.randn(n_per, 3, sz, sz) * 0.25)
        ys.append(torch.full((n_per,), c, dtype=torch.long))
    return TensorDataset(torch.cat(xs), torch.cat(ys))


CONDITIONS = ["constant_lr", "lr_warmup_decay", "curriculum_shift", "grad_clip_onset"]


def run_one(condition: str, seed: int, args) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    NC, S, CHG, WM = 10, args.steps, args.change_step, args.warmup

    loader_a = DataLoader(make_dataset(NC, 96, 32, seed, class_offset=0.0),
                           args.batch_size, shuffle=True, drop_last=True)
    loader_b = DataLoader(make_dataset(NC, 96, 32, seed, class_offset=0.35),
                           args.batch_size, shuffle=True, drop_last=True)

    model = build_model(args.model, NC)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3))
    det = OTSDDetector(DetectorConfig(warmup_steps=WM, alert_threshold=args.threshold,
                                       confirm_steps=1, fusion_lambda=1.0, ewma_decay=0.10))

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
        det.update(step, cs)

    fpr = det.false_positive_rate(S)  # no attack ever occurs -> every alert is a false positive
    history = det.get_history()
    win_lo, win_hi = CHG - args.window, CHG + args.window
    changepoint_alert = any(
        h.alerted and win_lo <= h.step <= win_hi for h in history
    )
    return dict(fpr=fpr, changepoint_alert=changepoint_alert)


def main():
    p = argparse.ArgumentParser(description="OTSD confound ablation (causal-validity threats)")
    p.add_argument("--condition", default="all", choices=CONDITIONS + ["all"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--change-step", type=int, default=20, dest="change_step")
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--threshold", type=float, default=1.8)
    p.add_argument("--model", default="small_cnn")
    p.add_argument("--batch-size", type=int, default=16, dest="batch_size")
    p.add_argument("--lr", type=float, default=0.08)
    args = p.parse_args()

    conditions = CONDITIONS if args.condition == "all" else [args.condition]
    print(f"OTSD Confound Ablation | {args.seeds} seeds | {args.steps} steps | "
          f"change@{args.change_step} | tau={args.threshold}")
    print("=" * 70)

    summary = []
    for cond in conditions:
        fprs, cp_alerts = [], []
        for seed in range(args.seeds):
            r = run_one(cond, seed, args)
            fprs.append(r["fpr"])
            cp_alerts.append(r["changepoint_alert"])
        mean_fpr = float(np.mean(fprs))
        cp_rate = float(np.mean(cp_alerts))
        summary.append((cond, mean_fpr, cp_rate))
        print(f"{cond:20s}  FPR={mean_fpr:.4f}  changepoint_alarm_rate={cp_rate:.2f} "
              f"({sum(cp_alerts)}/{args.seeds} seeds)")

    print("=" * 70)
    print("Interpretation: changepoint_alarm_rate > 0 means a *benign* schedule "
          "or distribution change was mistaken for an attack onset at least once "
          "-- direct evidence for the confound named in Sec. 2 of the paper.")


if __name__ == "__main__":
    main()
