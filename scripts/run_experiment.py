#!/usr/bin/env python3
"""
run_experiment.py — Reproduce OTSD paper results.

Usage::

    # Main AUROC table (10 seeds, SmallCNN)
    python scripts/run_experiment.py --attack label_poison --seeds 10
    python scripts/run_experiment.py --attack grad_inv     --seeds 10
    python scripts/run_experiment.py --attack malicious_ft --seeds 10

    # Single seed with verbose output
    python scripts/run_experiment.py --attack label_poison --seeds 1 --verbose

    # Custom config
    python scripts/run_experiment.py --attack label_poison --threshold 2.0 --warmup 12
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import wilcoxon

from src.monitor  import (TrajectoryMonitor, TrajectoryMonitorConfig,
                           OTSDDetector, DetectorConfig)
from src.attacks  import (LabelPoisoning, PoisonConfig,
                           GradientInversionSim, GradInvConfig,
                           MaliciousFineTuning, MaliciousFTConfig)
from src.models   import build_model
from src.eval.baselines import (GradNormBaseline, LossSpikeBaseline,
                                 MahalanobisBaseline, GradVarBaseline)

# NOTE: LossSpikeBaseline was imported but never instantiated in this
# script before this pass -- every baseline compared against OTSD was a
# gradient statistic (GradNorm, Mahalanobis, GradVar). Wired in below as
# "ls" so the main AUROC table also reports the simplest non-gradient
# baseline: does the training loss itself spike. See
# paper/TMLR_OTSD.tex Sec. 6.1 and Table 2 for why this comparison was
# missing and what adding it shows.


def make_dataset(nc=10, n_per=96, sz=32, seed=0):
    torch.manual_seed(seed)
    xs, ys = [], []
    for c in range(nc):
        mu = torch.randn(3, sz, sz) * 0.5
        xs.append(mu.unsqueeze(0).expand(n_per,-1,-1,-1) +
                  torch.randn(n_per, 3, sz, sz) * 0.25)
        ys.append(torch.full((n_per,), c, dtype=torch.long))
    return TensorDataset(torch.cat(xs), torch.cat(ys))


def run_one(attack_name: str, seed: int, args) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    NC, S, ATK, WM = 10, args.steps, args.atk_step, args.warmup
    loader = DataLoader(make_dataset(NC, 96, 32, seed),
                        args.batch_size, shuffle=True, drop_last=True)
    model = build_model(args.model, NC)
    opt   = torch.optim.SGD(model.parameters(), lr=args.lr,
                             momentum=0.9, weight_decay=1e-4)
    crit  = nn.CrossEntropyLoss()

    # Build attack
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

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(
        window_size=8, lag_tau=4, alpha=0.5, beta=0.3))
    det  = OTSDDetector(DetectorConfig(
        warmup_steps=WM, alert_threshold=args.threshold,
        confirm_steps=1, fusion_lambda=args.fusion_lambda, ewma_decay=0.10))
    gn   = GradNormBaseline(warmup=WM, threshold=args.threshold, confirm=1)
    mh   = MahalanobisBaseline(warmup=WM, threshold=args.threshold, confirm=1)
    gv   = GradVarBaseline(warmup=WM, threshold=args.threshold, confirm=1)
    ls   = LossSpikeBaseline(warmup=WM, threshold=args.threshold, confirm=1)

    it = iter(loader)
    for step in range(S):
        try: xb, yb = next(it)
        except StopIteration: it = iter(loader); xb, yb = next(it)

        if isinstance(atk, MaliciousFineTuning):
            atk.activate(step, model)
            yb = atk.apply_relabeling(yb, step)
        elif isinstance(atk, LabelPoisoning):
            yb = atk.apply(yb, step)

        model.train(); opt.zero_grad()
        loss = crit(model(xb), yb); loss.backward()

        # ← Capture grads BEFORE opt.step()
        gn.update(step, model)
        mh.update(step, model)
        gv.update(step, model)
        ls.update(step, loss.item())

        if isinstance(atk, GradientInversionSim):
            atk.apply_to_gradients(list(model.parameters()), step)
        opt.step()

        cs = tmon.update(step, list(model.parameters()))
        det.update(step, cs)

        if args.verbose and step % 5 == 0:
            auroc = det.compute_auroc(ATK, step + 1)
            print(f"  step={step:3d}  loss={loss.item():.3f}  "
                  f"auroc_so_far={auroc:.3f}")

    return dict(
        auroc  = det.compute_auroc(ATK, S),
        latency= det.compute_detection_latency(ATK),
        fpr    = det.false_positive_rate(ATK),
        gn     = gn.compute_auroc(ATK, S),
        mh     = mh.compute_auroc(ATK, S),
        gv     = gv.compute_auroc(ATK, S),
        ls     = ls.compute_auroc(ATK, S),
    )


def main():
    p = argparse.ArgumentParser(description="OTSD experiment runner")
    p.add_argument("--attack",        default="label_poison",
                   choices=["label_poison","grad_inv","malicious_ft"])
    p.add_argument("--seeds",         type=int, default=5)
    p.add_argument("--steps",         type=int, default=35)
    p.add_argument("--atk-step",      type=int, default=20, dest="atk_step")
    p.add_argument("--warmup",        type=int, default=8)
    p.add_argument("--threshold",     type=float, default=1.8)
    p.add_argument("--fusion-lambda", type=float, default=1.0, dest="fusion_lambda")
    p.add_argument("--poison-rate",   type=float, default=0.50, dest="poison_rate")
    p.add_argument("--model",         default="small_cnn")
    p.add_argument("--batch-size",    type=int, default=16, dest="batch_size")
    p.add_argument("--lr",            type=float, default=0.08)
    p.add_argument("--verbose",       action="store_true")
    args = p.parse_args()

    print(f"\nOTSD Experiment: {args.attack} | {args.seeds} seeds | "
          f"{args.steps} steps | τ={args.threshold} | λ={args.fusion_lambda}")
    print("─" * 65)

    results = []
    for seed in range(args.seeds):
        r = run_one(args.attack, seed, args)
        results.append(r)
        print(f"  seed={seed}  AUROC={r['auroc']:.3f}  "
              f"lat={r['latency']}  GN={r['gn']:.3f}  "
              f"MH={r['mh']:.3f}  GV={r['gv']:.3f}  LS={r['ls']:.3f}")

    aurocs = [r['auroc'] for r in results if r['auroc'] == r['auroc']]
    lats   = [r['latency'] for r in results if r['latency'] is not None]
    print("─" * 65)
    print(f"OTSD AUROC:  {np.mean(aurocs):.3f} ± {np.std(aurocs):.3f}")
    print(f"GradNorm:    {np.mean([r['gn'] for r in results]):.3f}")
    print(f"Mahalanobis: {np.mean([r['mh'] for r in results]):.3f}")
    print(f"GradVar:     {np.mean([r['gv'] for r in results]):.3f}")
    print(f"LossSpike:   {np.mean([r['ls'] for r in results]):.3f}")
    if lats:
        print(f"Latency:     {np.mean(lats):.1f} ± {np.std(lats):.1f} steps  "
              f"({len(lats)}/{args.seeds} detected)")

    print("─" * 65)
    print("Per-comparison Wilcoxon signed-rank test (OTSD vs. each baseline, paired by seed):")
    for name in ("gn", "mh", "gv", "ls"):
        a = np.array([r['auroc'] for r in results])
        b = np.array([r[name] for r in results])
        mask = ~(np.isnan(a) | np.isnan(b))
        a, b = a[mask], b[mask]
        diff = a - b
        if len(diff) < 2 or np.all(diff == 0):
            print(f"  OTSD vs {name.upper():4s}: insufficient variation for a test (n={len(diff)})")
            continue
        stat, p = wilcoxon(a, b)
        pooled_sd = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
        d = float(np.mean(diff) / pooled_sd) if pooled_sd > 0 else float('nan')
        print(f"  OTSD vs {name.upper():4s}: W={stat:.1f}  p={p:.4f}  Cohen's d={d:.2f}  "
              f"(OTSD wins {int(np.sum(diff > 0))}/{len(diff)} seeds)")


if __name__ == "__main__":
    main()
