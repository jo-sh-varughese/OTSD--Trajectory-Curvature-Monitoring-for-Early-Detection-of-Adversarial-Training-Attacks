#!/usr/bin/env python3
"""
run_eprocess_confound.py -- Re-runs the confound ablation from
run_confound_ablation.py (paper/TAE2026_OTSD.tex Sec.2's 35.6%-FPR
finding under LR warmup+decay) with BettingEProcessDetector alongside
OTSDDetector, on the identical benign-only protocol. This is the central
question paper/EValues2026_OTSD.tex is built around: does a formally
anytime-valid e-process actually survive the confound that broke the ad
hoc detector, or is LR-schedule-induced non-stationarity a null-
misspecification problem no amount of formal machinery fixes on its own?

Usage::

    python scripts/run_eprocess_confound.py --seeds 10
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
                          OTSDDetector, DetectorConfig,
                          BettingEProcessDetector, EProcessConfig)
from src.models import build_model
from scripts.run_confound_ablation import make_dataset, CONDITIONS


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
    old_det = OTSDDetector(DetectorConfig(warmup_steps=WM, alert_threshold=args.threshold,
                                           confirm_steps=1, fusion_lambda=1.0, ewma_decay=0.10))
    new_det = BettingEProcessDetector(EProcessConfig(warmup_steps=WM))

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
        old_det.update(step, cs)
        raw = cs.curvature_score if cs else 0.0
        new_det.update(step, raw)

    old_fpr = old_det.false_positive_rate(S)
    old_hist = old_det.get_history()
    win_lo, win_hi = CHG - args.window, CHG + args.window
    old_cp = any(h.alerted and win_lo <= h.step <= win_hi for h in old_hist)

    new_hist = new_det.get_history()
    new_crossed_a05 = any((not h.in_warmup) and h.e_value >= 20.0 for h in new_hist)   # alpha=0.05
    new_crossed_a01 = any((not h.in_warmup) and h.e_value >= 100.0 for h in new_hist)  # alpha=0.01
    new_cp_a05 = any((not h.in_warmup) and h.e_value >= 20.0 and win_lo <= h.step <= win_hi for h in new_hist)
    new_max_e = max((h.e_value for h in new_hist if not h.in_warmup), default=float('nan'))

    return dict(old_fpr=old_fpr, old_cp=old_cp,
                new_alarm_a05=new_crossed_a05, new_alarm_a01=new_crossed_a01,
                new_cp_a05=new_cp_a05, new_max_e=new_max_e)


def main():
    p = argparse.ArgumentParser(description="e-process confound ablation (see module docstring)")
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
    print(f"e-process Confound Ablation | {args.seeds} seeds | {args.steps} steps | "
          f"change@{args.change_step}")
    print("=" * 90)

    for cond in conditions:
        old_fprs, old_cps, new_a05, new_a01, new_cps, max_es = [], [], [], [], [], []
        for seed in range(args.seeds):
            r = run_one(cond, seed, args)
            old_fprs.append(r["old_fpr"]); old_cps.append(r["old_cp"])
            new_a05.append(r["new_alarm_a05"]); new_a01.append(r["new_alarm_a01"])
            new_cps.append(r["new_cp_a05"]); max_es.append(r["new_max_e"])
        print(f"{cond:20s}  old_FPR={np.mean(old_fprs):.4f} old_changepoint={np.mean(old_cps):.2f}  |  "
              f"new_alarm@.05={np.mean(new_a05):.2f} ({sum(new_a05)}/{args.seeds})  "
              f"new_alarm@.01={np.mean(new_a01):.2f} ({sum(new_a01)}/{args.seeds})  "
              f"new_changepoint@.05={np.mean(new_cps):.2f}  mean_max_E={np.mean(max_es):.2f}")

    print("=" * 90)
    print("old_FPR/changepoint: OTSDDetector, exactly as in run_confound_ablation.py.")
    print("new_alarm@alpha: fraction of seeds where E_t ever crosses 1/alpha (an anytime-valid")
    print("  alert at level alpha) at ANY point in this purely benign run -- the event Ville's")
    print("  inequality bounds by alpha under a CORRECTLY SPECIFIED null. A rate far above alpha")
    print("  here means the LR-schedule confound is a null-MISSPECIFICATION problem that survives")
    print("  the switch to a formally anytime-valid test, not something formal validity fixes for free.")


if __name__ == "__main__":
    main()
