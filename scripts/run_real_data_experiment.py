#!/usr/bin/env python3
"""
run_real_data_experiment.py — Real-dataset validation, addressing the
"synthetic-only" external-validity limitation named in paper/TAE2026_OTSD.tex.

Supports MNIST / FashionMNIST (small, fast download; default) and CIFAR-10
with a CIFAR-adapted ResNet-18 (11.2M params, `--dataset cifar10`). MNIST/
FashionMNIST are ~11-30MB downloads and were used for the results reported
in the paper because CIFAR-10 (170MB) was not feasible to download on the
bandwidth available at experiment time -- this is disclosed explicitly
rather than silently substituted. CIFAR-10/ResNet-18 remains future work
(see paper/CHAIR_PLAN.md).

CPU-feasible by design: small step budget and batch size, reported honestly
as a reduced-scale real-data confirmation, not a full training run.

Usage::

    python scripts/run_cifar_experiment.py --dataset mnist --attack label_poison --seeds 5
    python scripts/run_cifar_experiment.py --dataset fashion_mnist --attack malicious_ft --seeds 5
    python scripts/run_cifar_experiment.py --dataset cifar10 --model resnet18 --attack label_poison --seeds 5
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Subset

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig, OTSDDetector, DetectorConfig
from src.attacks import (LabelPoisoning, PoisonConfig,
                          GradientInversionSim, GradInvConfig,
                          MaliciousFineTuning, MaliciousFTConfig)
from src.models import build_model
from src.eval.baselines import (GradNormBaseline, MahalanobisBaseline,
                                 GradVarBaseline, LossSpikeBaseline)

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")

DATASETS = {
    "mnist":         (torchvision.datasets.MNIST,        1, (0.1307,), (0.3081,)),
    "fashion_mnist":  (torchvision.datasets.FashionMNIST, 1, (0.2860,), (0.3530,)),
    "cifar10":        (torchvision.datasets.CIFAR10,      3, (0.4914, 0.4822, 0.4465),
                                                              (0.2470, 0.2435, 0.2616)),
}


def cifar_resnet18(num_classes: int = 10) -> nn.Module:
    """Standard CIFAR stem adaptation: 3x3/stride-1 conv, no initial maxpool
    (the stock ResNet-18 stem downsamples 32x32 inputs to ~1x1 too fast)."""
    m = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


def build_real_model(name: str, num_classes: int = 10) -> nn.Module:
    if name == "resnet18":
        return cifar_resnet18(num_classes)
    return build_model(name, num_classes)


def get_loader(dataset: str, batch_size: int, n_subset: int, seed: int) -> DataLoader:
    cls, n_ch, mean, std = DATASETS[dataset]
    tfm_list = [torchvision.transforms.Resize((32, 32)),
                torchvision.transforms.ToTensor()]
    if n_ch == 1:
        tfm_list.append(torchvision.transforms.Lambda(lambda x: x.expand(3, -1, -1)))
        mean, std = mean * 3, std * 3
    tfm_list.append(torchvision.transforms.Normalize(mean, std))
    tfm = torchvision.transforms.Compose(tfm_list)
    ds = cls(root=os.path.join(DATA_ROOT, dataset), train=True, download=True, transform=tfm)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n_subset].tolist()
    return DataLoader(Subset(ds, idx), batch_size=batch_size, shuffle=True, drop_last=True)


def run_one(attack_name: str, seed: int, args) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    NC, S, ATK, WM = 10, args.steps, args.atk_step, args.warmup

    loader = get_loader(args.dataset, args.batch_size, args.n_subset, seed)
    model = build_real_model(args.model, NC)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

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

    tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=args.alpha, beta=args.beta,
                                                       param_filter=args.param_filter))
    det = OTSDDetector(DetectorConfig(warmup_steps=WM, alert_threshold=args.threshold,
                                       confirm_steps=1, fusion_lambda=1.0, ewma_decay=0.10))
    gn = GradNormBaseline(warmup=WM, threshold=args.threshold, confirm=1)
    mh = MahalanobisBaseline(warmup=WM, threshold=args.threshold, confirm=1)
    gv = GradVarBaseline(warmup=WM, threshold=args.threshold, confirm=1)
    ls = LossSpikeBaseline(warmup=WM, threshold=args.threshold, confirm=1)

    it = iter(loader)
    for step in range(S):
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
            print(f"    step={step:3d} loss={loss.item():.3f}")

    return dict(
        auroc=det.compute_auroc(ATK, S),
        latency=det.compute_detection_latency(ATK),
        fpr=det.false_positive_rate(ATK),
        gn=gn.compute_auroc(ATK, S),
        mh=mh.compute_auroc(ATK, S),
        gv=gv.compute_auroc(ATK, S),
        ls=ls.compute_auroc(ATK, S),
    )


def main():
    p = argparse.ArgumentParser(description="OTSD real-data validation (MNIST/FashionMNIST/CIFAR-10)")
    p.add_argument("--dataset", default="mnist", choices=list(DATASETS.keys()))
    p.add_argument("--model", default="small_cnn",
                   choices=["small_cnn", "tiny_cnn", "medium_cnn", "tiny_transformer", "resnet18"])
    p.add_argument("--attack", default="label_poison",
                    choices=["label_poison", "grad_inv", "malicious_ft"])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--atk-step", type=int, default=15, dest="atk_step")
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--threshold", type=float, default=1.8)
    p.add_argument("--poison-rate", type=float, default=0.50, dest="poison_rate")
    p.add_argument("--batch-size", type=int, default=32, dest="batch_size")
    p.add_argument("--n-subset", type=int, default=2000, dest="n_subset")
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--alpha", type=float, default=0.5,
                    help="Curvature vs smoothness weight in curvature_score.")
    p.add_argument("--beta", type=float, default=0.3,
                    help="Lag-divergence weight in curvature_score. See "
                         "scripts/trace_original.py: at ResNet-18 scale the "
                         "divergence term is persistently elevated (0.9-1.5) "
                         "even during benign training, contributing noise "
                         "rather than signal; beta=0 disables it.")
    p.add_argument("--param-filter", default=None, choices=[None, "affine", "weight"],
                    dest="param_filter",
                    help="Restrict curvature to a parameter subset (see "
                         "src/monitor/trajectory.py TrajectoryMonitorConfig.param_filter). "
                         "'affine' = BatchNorm gamma/beta + biases only.")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    print(f"\nOTSD Real-Data Experiment: dataset={args.dataset} model={args.model} "
          f"attack={args.attack} | {args.seeds} seeds | "
          f"{args.steps} steps | subset={args.n_subset} | batch={args.batch_size}")
    print("-" * 70)

    results = []
    for seed in range(args.seeds):
        r = run_one(args.attack, seed, args)
        results.append(r)
        print(f"  seed={seed}  AUROC={r['auroc']:.3f}  lat={r['latency']}  "
              f"GN={r['gn']:.3f}  MH={r['mh']:.3f}  GV={r['gv']:.3f}  LS={r['ls']:.3f}")

    aurocs = [r['auroc'] for r in results if r['auroc'] == r['auroc']]
    lats = [r['latency'] for r in results if r['latency'] is not None]
    print("-" * 70)
    print(f"OTSD AUROC:  {np.mean(aurocs):.3f} +/- {np.std(aurocs):.3f}  (n={len(aurocs)})")
    print(f"GradNorm:    {np.mean([r['gn'] for r in results]):.3f}")
    print(f"Mahalanobis: {np.mean([r['mh'] for r in results]):.3f}")
    print(f"GradVar:     {np.mean([r['gv'] for r in results]):.3f}")
    print(f"LossSpike:   {np.mean([r['ls'] for r in results]):.3f}")
    if lats:
        print(f"Latency:     {np.mean(lats):.1f} +/- {np.std(lats):.1f} steps "
              f"({len(lats)}/{args.seeds} detected)")


if __name__ == "__main__":
    main()
