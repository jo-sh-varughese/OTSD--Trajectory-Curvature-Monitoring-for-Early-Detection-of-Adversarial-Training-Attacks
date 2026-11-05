#!/usr/bin/env python3
"""
run_cusum_experiment.py — CUSUM (cumulative-sum) detector experiment,
addressing the "absorption" limitation in paper/TAE2026_OTSD.tex Sec. 8:
the standard instantaneous z-score detector alerts once at attack onset,
then the EWMA baseline re-normalizes around the compromised state and
stops flagging even though the attack continues. Every prior fix attempt
for the CIFAR-10/ResNet-18 gap (parameter-shape grouping, per-dimension
whitening, dropping the divergence term, gradient-trajectory curvature,
last-layer-only curvature, curvature+Mahalanobis fusion) modified the
SIGNAL and topped out around 0.69-0.71 AUROC, never beating Mahalanobis.
This script instead modifies the DETECTOR: S_t = max(0, S_{t-1} + (z_t - k))
accumulates persistent sub-threshold elevation instead of discarding it
each step, and S_t itself is used as the AUROC score.

Curvature config: beta=0 (drops the divergence term; a trace-level
diagnosis, scripts/trace_original.py, found divergence persistently
elevated at ResNet-18 scale even during benign training, contributing
noise rather than signal -- this was the best single signal-level fix
found before CUSUM).

Usage::

    python scripts/run_cusum_experiment.py --dataset cifar10 --model resnet18 --attack malicious_ft --seeds 10
    python scripts/run_cusum_experiment.py --dataset mnist_synthetic --attack label_poison --seeds 10
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig
from src.monitor._calibration import CalibratedEWMA
from src.attacks import (LabelPoisoning, PoisonConfig,
                          GradientInversionSim, GradInvConfig,
                          MaliciousFineTuning, MaliciousFTConfig)
from src.eval.baselines import GradNormBaseline, MahalanobisBaseline, GradVarBaseline
from src.models import build_model


def build_attack(name, atk_step, seed):
    if name == "label_poison":
        return LabelPoisoning(PoisonConfig(poison_rate=0.50, attack_start_step=atk_step, num_classes=10, seed=seed))
    if name == "grad_inv":
        return GradientInversionSim(GradInvConfig(attack_start_step=atk_step, perturbation_scale=0.28, seed=seed))
    if name == "malicious_ft":
        return MaliciousFineTuning(MaliciousFTConfig(attack_start_step=atk_step, perturbation_scale=0.06,
                                                        relabel_rate=0.60, num_classes=10, seed=seed))
    raise ValueError(f"Unknown attack: {name}")


def run_one(attack_name, seed, args):
    torch.manual_seed(seed); np.random.seed(seed)

    if args.dataset == "cifar10":
        from scripts.run_real_data_experiment import cifar_resnet18, get_loader
        loader = get_loader("cifar10", args.batch_size, args.n_subset, seed)
        model = cifar_resnet18(10)
    else:  # synthetic SmallCNN benchmark, matching scripts/run_experiment.py
        from scripts.run_experiment import make_dataset
        loader = DataLoader(make_dataset(10, 96, 32, seed), args.batch_size, shuffle=True, drop_last=True)
        model = build_model("small_cnn", 10)

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    atk = build_attack(attack_name, args.atk_step, seed)

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=args.beta,
                                                       kappa_clip=args.kappa_clip))
    ewma = CalibratedEWMA(warmup_steps=args.warmup, decay=0.10)

    gn = GradNormBaseline(warmup=args.warmup, threshold=args.threshold, confirm=1)
    mh = MahalanobisBaseline(warmup=args.warmup, threshold=args.threshold, confirm=1)
    gv = GradVarBaseline(warmup=args.warmup, threshold=args.threshold, confirm=1)

    steps_scores = []
    cusum = 0.0
    it = iter(loader)
    for step in range(args.steps):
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

        gn.update(step, model); mh.update(step, model); gv.update(step, model)

        if isinstance(atk, GradientInversionSim):
            atk.apply_to_gradients(list(model.parameters()), step)
        opt.step()

        cs = tmon.update(step, list(model.parameters()))
        raw = cs.curvature_score if cs else 0.0
        z, in_wm = ewma.update(raw)
        if not in_wm:
            cusum = max(0.0, cusum + (z - args.cusum_k))
            steps_scores.append((step, cusum))

    from sklearn.metrics import roc_auc_score
    labels = [1 if s >= args.atk_step else 0 for s, _ in steps_scores]
    scores = [c for _, c in steps_scores]
    auroc = float('nan')
    if len(set(labels)) >= 2:
        try:
            auroc = float(roc_auc_score(labels, scores))
        except Exception:
            pass

    return dict(
        cusum=auroc,
        gn=gn.compute_auroc(args.atk_step, args.steps),
        mh=mh.compute_auroc(args.atk_step, args.steps),
        gv=gv.compute_auroc(args.atk_step, args.steps),
    )


def main():
    p = argparse.ArgumentParser(description="CUSUM detector experiment (see module docstring)")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "mnist_synthetic"])
    p.add_argument("--attack", default="malicious_ft", choices=["label_poison", "grad_inv", "malicious_ft"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--beta", type=float, default=0.0, help="curvature_score divergence weight (0.0 = best fix found)")
    p.add_argument("--cusum-k", type=float, default=0.5, dest="cusum_k", help="CUSUM slack parameter")
    p.add_argument("--kappa-clip", type=float, default=None, dest="kappa_clip",
                    help="Cap kappa at this value before it enters curvature_score, to test "
                         "whether the malicious-FT CUSUM win survives clipping the near-zero-"
                         "velocity-norm outlier disclosed in paper/TMLR_OTSD.tex Sec. 6.6.")
    p.add_argument("--threshold", type=float, default=1.8)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    if args.dataset == "cifar10":
        args.warmup, args.steps, args.atk_step = 6, 30, 15
        args.batch_size, args.n_subset, args.lr = 32, 2000, 0.02
    else:
        args.warmup, args.steps, args.atk_step = 8, 35, 20
        args.batch_size, args.n_subset, args.lr = 16, None, 0.08

    print(f"\nCUSUM experiment: dataset={args.dataset} attack={args.attack} | "
          f"{args.seeds} seeds | beta={args.beta} | cusum_k={args.cusum_k}")
    print("-" * 70)

    results = []
    for seed in range(args.seeds):
        r = run_one(args.attack, seed, args)
        results.append(r)
        print(f"  seed={seed}  cusum={r['cusum']:.3f}  GN={r['gn']:.3f}  MH={r['mh']:.3f}  GV={r['gv']:.3f}")

    print("-" * 70)
    print(f"CUSUM AUROC: {np.nanmean([r['cusum'] for r in results]):.3f} "
          f"+/- {np.nanstd([r['cusum'] for r in results]):.3f}")
    print(f"GradNorm:    {np.mean([r['gn'] for r in results]):.3f}")
    print(f"Mahalanobis: {np.mean([r['mh'] for r in results]):.3f}")
    print(f"GradVar:     {np.mean([r['gv'] for r in results]):.3f}")


if __name__ == "__main__":
    main()
