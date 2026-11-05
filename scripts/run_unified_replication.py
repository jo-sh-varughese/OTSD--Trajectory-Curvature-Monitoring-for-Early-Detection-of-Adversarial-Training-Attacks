#!/usr/bin/env python3
"""
run_unified_replication.py -- one training run per (condition, seed); every
e-process construction in the paper consumes the IDENTICAL curvature stream.
Larger-seed replication of the long-horizon confound ablation (the paper's
original tables use 10 seeds; this uses --seeds, default 50).

Writes a JSON of per-seed alarm indicators and log E_max.

Usage::
    python scripts/run_unified_replication.py --seeds 50 --out results_unified.json
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.monitor import (TrajectoryMonitor, TrajectoryMonitorConfig,
                         BettingEProcessDetector, EProcessConfig,
                         RestartingEProcessDetector, RestartConfig,
                         MultiScaleRestartDetector, MultiScaleConfig,
                         DriftTolerantEProcessDetector, DriftConfig,
                         NormalMixtureEProcessDetector, NormalMixtureConfig)
from src.models import build_model
from scripts.run_confound_ablation import make_dataset

CONSTRUCTIONS = ["single", "restart30", "restart15", "multiscale", "drift", "reweighted"]


def build(S):
    return {
        "single": BettingEProcessDetector(EProcessConfig(warmup_steps=30)),
        "restart30": RestartingEProcessDetector(RestartConfig(window=30, warmup_steps=8, n_windows=5)),
        "restart15": RestartingEProcessDetector(RestartConfig(window=15, warmup_steps=5, n_windows=10)),
        "multiscale": MultiScaleRestartDetector(MultiScaleConfig(scales=((15, 5), (30, 8), (60, 10)), total_steps=S)),
        "drift": DriftTolerantEProcessDetector(DriftConfig(warmup_steps=8, drift_coefficient=0.02)),
        "reweighted": NormalMixtureEProcessDetector(NormalMixtureConfig(warmup_steps=8, drift_coefficient=0.0)),
    }


def alarmed(name, det, a):
    if name in ("restart30", "restart15", "multiscale"):
        return det.ensemble_alert(a) is not None
    return det.first_crossing(a) is not None


def run_one(condition, seed, S=150, lr=0.08, bs=16):
    torch.manual_seed(seed); np.random.seed(seed)
    NC = 10
    loader = DataLoader(make_dataset(NC, 96, 32, seed, class_offset=0.0), bs, shuffle=True, drop_last=True)
    model = build_model("small_cnn", NC)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3))
    dets = build(S)
    it = iter(loader)

    def lr_at(step):
        if condition != "lr_warmup_decay":
            return lr
        w = 10
        if step < w:
            return lr * (step + 1) / w
        t = (step - w) / max(1, S - w)
        return lr * 0.5 * (1 + np.cos(np.pi * t))

    for step in range(S):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(loader); xb, yb = next(it)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        model.train(); opt.zero_grad()
        crit(model(xb), yb).backward(); opt.step()
        cs = tmon.update(step, list(model.parameters()))
        raw = cs.curvature_score if cs else 0.0
        for d in dets.values():
            d.update(step, raw)
    return {n: {"a05": alarmed(n, d, 0.05), "a01": alarmed(n, d, 0.01)} for n, d in dets.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--out", default="results_unified.json")
    args = p.parse_args()
    out = {}
    for cond in ("constant_lr", "lr_warmup_decay"):
        out[cond] = []
        for s in range(args.seeds):
            out[cond].append(run_one(cond, s))
            if (s + 1) % 10 == 0:
                print(cond, s + 1, flush=True)
        for n in CONSTRUCTIONS:
            k = sum(r[n]["a05"] for r in out[cond]); k1 = sum(r[n]["a01"] for r in out[cond])
            print(f"{cond:16s} {n:11s} @.05={k}/{args.seeds} @.01={k1}/{args.seeds}", flush=True)
    json.dump(out, open(args.out, "w"))


if __name__ == "__main__":
    main()
