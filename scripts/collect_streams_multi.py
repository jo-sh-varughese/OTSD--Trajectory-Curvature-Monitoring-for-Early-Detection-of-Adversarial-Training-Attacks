#!/usr/bin/env python3
"""
collect_streams_multi.py -- record SIX per-step channels for each (model, condition, seed) training run:
    0 curv   : curvature_score of the trajectory monitor
    1 loss   : training loss on the labels the optimizer actually sees (poisoned labels included)
    2 gnorm  : L2 norm of the gradient actually applied (after clipping / gradient perturbation)
    3 vnorm  : parameter-velocity norm
    4 smooth : smoothness term
    5 div    : divergence term
Conditions as in collect_streams.py (synthetic: 4 benign + 6 attacked; real: no curriculum).

Usage::
    python scripts/collect_streams_multi.py --dataset synthetic --model small_cnn --seeds 100-109 --out streams_m/dev_cnn.npz
    python scripts/collect_streams_multi.py --dataset mnist --model small_cnn --seeds 16000-16039 --out streams_m/mnist.npz
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from multiprocessing import Pool

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig
from src.attacks import (LabelPoisoning, PoisonConfig, GradientInversionSim, GradInvConfig,
                         MaliciousFineTuning, MaliciousFTConfig)
from src.models import build_model
from scripts.run_confound_ablation import make_dataset
from scripts.run_real_data_experiment import get_loader

CH = ["curv", "loss", "gnorm", "vnorm", "smooth", "div"]
CONDS_SYN = ["const", "cosine", "curriculum", "clipon", "lp", "gi", "mft", "lp_cos", "gi_cos", "mft_cos"]
CONDS_REAL = ["const", "cosine", "clipon", "lp", "gi", "mft", "lp_cos", "gi_cos", "mft_cos"]
NC = 10


def lr_at(step, S, base, cosine):
    if not cosine:
        return base
    w = 10
    if step < w:
        return base * (step + 1) / w
    t = (step - w) / max(1, S - w)
    return base * 0.5 * (1 + np.cos(np.pi * t))


def run_one(job):
    model_name, cond, seed, S, ONSET, lr, bs, dataset = job
    torch.set_num_threads(1)
    torch.manual_seed(seed); np.random.seed(seed)
    cosine = cond in ("cosine", "lp_cos", "gi_cos", "mft_cos")
    kind = cond.split("_")[0] if cond.split("_")[0] in ("lp", "gi", "mft") else None
    if dataset == "synthetic":
        la = DataLoader(make_dataset(NC, 96, 32, seed, class_offset=0.0), bs, shuffle=True, drop_last=True)
        lb = DataLoader(make_dataset(NC, 96, 32, seed, class_offset=0.35), bs, shuffle=True, drop_last=True)
    else:
        la = get_loader(dataset, bs, S * bs + 64, seed); lb = None
    model = build_model(model_name, NC)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3))
    atk = None
    if kind == "lp":
        atk = LabelPoisoning(PoisonConfig(poison_rate=0.5, attack_start_step=ONSET, num_classes=NC, seed=seed))
    elif kind == "gi":
        atk = GradientInversionSim(GradInvConfig(attack_start_step=ONSET, perturbation_scale=0.28, seed=seed))
    elif kind == "mft":
        atk = MaliciousFineTuning(MaliciousFTConfig(attack_start_step=ONSET, perturbation_scale=0.06,
                                                    relabel_rate=0.60, num_classes=NC, seed=seed))
    ia, ib = iter(la), (iter(lb) if lb is not None else None)
    out = np.zeros((S, len(CH)))
    for step in range(S):
        use_b = cond == "curriculum" and step >= ONSET
        try:
            xb, yb = next(ib if use_b else ia)
        except StopIteration:
            if use_b: ib = iter(lb); xb, yb = next(ib)
            else: ia = iter(la); xb, yb = next(ia)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, S, lr, cosine)
        if isinstance(atk, MaliciousFineTuning):
            atk.activate(step, model); yb = atk.apply_relabeling(yb, step)
        elif isinstance(atk, LabelPoisoning):
            yb = atk.apply(yb, step)
        model.train(); opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()
        if cond == "clipon" and step >= ONSET:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if isinstance(atk, GradientInversionSim):
            atk.apply_to_gradients(list(model.parameters()), step)
        gn = torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item()
        opt.step()
        cs = tmon.update(step, list(model.parameters()))
        out[step, 1] = loss.item(); out[step, 2] = gn
        if cs:
            out[step, 0] = cs.curvature_score; out[step, 3] = cs.velocity_norm
            out[step, 4] = cs.smoothness; out[step, 5] = cs.divergence
    return (cond, seed, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="synthetic")
    p.add_argument("--model", default="small_cnn")
    p.add_argument("--seeds", required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--onset", type=int, default=150)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--procs", type=int, default=14)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    conds = CONDS_SYN if a.dataset == "synthetic" else CONDS_REAL
    jobs = [(a.model, c, s, a.steps, a.onset, a.lr, a.bs, a.dataset) for s in range(lo, hi + 1) for c in conds]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.time(); res = {}
    with Pool(a.procs) as pool:
        for i, (c, s, arr) in enumerate(pool.imap_unordered(run_one, jobs)):
            res[f"{c}|{s}"] = arr
            if (i + 1) % 20 == 0:
                print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    np.savez(a.out, onset=a.onset, steps=a.steps, channels=np.array(CH), **res)
    print("saved", a.out, len(res), f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
