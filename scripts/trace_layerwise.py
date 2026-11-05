#!/usr/bin/env python3
"""
trace_layerwise.py — Hypothesis: neither affine-only (2 coarse groups) nor
last-layer-only (1 hand-picked layer) is the right granularity. Compute
curvature independently per TOP-LEVEL MODULE (conv1, bn1, layer1-4, fc --
7 groups for this ResNet-18), z-score each against its own calibrated
baseline, and fuse via max -- so the detector finds whichever specific
layer is most discriminative for a given attack, instead of a fixed a
priori guess. Generalizes both partial successes (affine-only,
last-layer-only) to their natural common structure.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
import collections

from src.monitor import TrajectoryMonitorConfig, OTSDDetector, DetectorConfig
from src.monitor.trajectory import CurvatureStats
from src.monitor._calibration import CalibratedEWMA
from src.attacks import (LabelPoisoning, PoisonConfig,
                          GradientInversionSim, GradInvConfig,
                          MaliciousFineTuning, MaliciousFTConfig)
from src.eval.baselines import GradNormBaseline, MahalanobisBaseline, GradVarBaseline
from scripts.run_real_data_experiment import cifar_resnet18, get_loader

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ATTACKS = sys.argv[2:] if len(sys.argv) > 2 else ["malicious_ft"]
WARMUP, STEPS, ATK_STEP, THRESHOLD = 6, 30, 15, 1.8
BATCH_SIZE, N_SUBSET, LR = 32, 2000, 0.02
BETA = 0.0   # carry forward the best single fix found so far


class LayerGroupedMonitor:
    def __init__(self, cfg, group_names):
        self.cfg = cfg
        self.groups = group_names
        maxlen = cfg.window_size + cfg.lag_tau + 4
        self._bufs = {g: collections.deque(maxlen=maxlen) for g in group_names}

    def update(self, step, named_params):
        by_group = collections.defaultdict(list)
        for name, p in named_params:
            top = name.split('.')[0]
            by_group[top].append(p.detach().cpu().float().view(-1))

        out = {}
        for g in self.groups:
            parts = by_group.get(g)
            flat = torch.cat(parts) if parts else torch.zeros(1)
            buf = self._bufs[g]
            buf.append(flat)
            if len(buf) < 3:
                continue
            b = list(buf)
            v_t, v_tm1 = b[-1], b[-2]
            a_t = v_t - v_tm1
            v_norm = float(v_t.norm()) + self.cfg.eps
            a_norm = float(a_t.norm())
            vtm1_norm = float(v_tm1.norm()) + self.cfg.eps
            kappa = a_norm / (v_norm ** self.cfg.velocity_power)
            cos_s = float(torch.dot(v_t, v_tm1)) / (v_norm * vtm1_norm)
            cos_s = float(max(-1.0, min(1.0, cos_s)))
            div = 0.0
            lag = self.cfg.lag_tau
            if len(b) >= lag + 2:
                v_lag = b[-(lag + 1)] - b[-(lag + 2)]
                vlag_norm = float(v_lag.norm()) + self.cfg.eps
                if v_norm > self.cfg.eps and vlag_norm > self.cfg.eps:
                    diff = v_t / v_norm - v_lag / vlag_norm
                    div = float(diff.norm())
            score = self.cfg.alpha * kappa + (1 - self.cfg.alpha) * (1 - cos_s) + self.cfg.beta * div
            out[g] = CurvatureStats(step=step, curvature=kappa, velocity_norm=v_norm - self.cfg.eps,
                                     smoothness=cos_s, divergence=div, curvature_score=score)
        return out if out else None


class LayerGroupedDetector:
    def __init__(self, group_names, warmup, threshold, decay=0.10):
        self.groups = group_names
        self.threshold = threshold
        self._ewmas = {g: CalibratedEWMA(warmup_steps=warmup, decay=decay) for g in group_names}
        self._history = []  # (step, fused_z, in_warmup, best_group)

    def update(self, step, grouped_stats):
        zs, in_wm = {}, True
        for g, ewma in self._ewmas.items():
            stats = grouped_stats.get(g) if grouped_stats else None
            raw = stats.curvature_score if stats else 0.0
            z, wm = ewma.update(raw)
            zs[g] = z
            in_wm = in_wm and wm
        best_g = max(zs, key=zs.get) if zs else None
        fused = zs[best_g] if best_g else 0.0
        self._history.append((step, fused, in_wm, best_g))

    def compute_auroc(self, attack_start_step, total_steps):
        from sklearn.metrics import roc_auc_score
        post = [h for h in self._history if not h[2]]
        if len(post) < 2:
            return float('nan')
        scores = [h[1] for h in post]
        labels = [1 if h[0] >= attack_start_step else 0 for h in post]
        if len(set(labels)) < 2:
            return float('nan')
        try:
            return float(roc_auc_score(labels, scores))
        except Exception:
            return float('nan')

    def top_groups_during_attack(self, attack_start_step):
        c = collections.Counter(h[3] for h in self._history if h[0] >= attack_start_step and not h[2])
        return c.most_common(3)


def build_attack(name, seed):
    if name == "label_poison":
        return LabelPoisoning(PoisonConfig(poison_rate=0.50, attack_start_step=ATK_STEP, num_classes=10, seed=seed))
    if name == "grad_inv":
        return GradientInversionSim(GradInvConfig(attack_start_step=ATK_STEP, perturbation_scale=0.28, seed=seed))
    if name == "malicious_ft":
        return MaliciousFineTuning(MaliciousFTConfig(attack_start_step=ATK_STEP, perturbation_scale=0.06,
                                                        relabel_rate=0.60, num_classes=10, seed=seed))
    raise ValueError(name)


def run_one(attack_name, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    loader = get_loader("cifar10", BATCH_SIZE, N_SUBSET, seed)
    model = cifar_resnet18(10)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    atk = build_attack(attack_name, seed)

    group_names = sorted(set(n.split('.')[0] for n, _ in model.named_parameters()))
    cfg = TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=BETA)
    lmon = LayerGroupedMonitor(cfg, group_names)
    ldet = LayerGroupedDetector(group_names, WARMUP, THRESHOLD)

    gn = GradNormBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)
    mh = MahalanobisBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)
    gv = GradVarBaseline(warmup=WARMUP, threshold=THRESHOLD, confirm=1)

    it = iter(loader)
    for step in range(STEPS):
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

        gs = lmon.update(step, list(model.named_parameters()))
        ldet.update(step, gs)

    return dict(
        layerwise=ldet.compute_auroc(ATK_STEP, STEPS),
        top_groups=ldet.top_groups_during_attack(ATK_STEP),
        gn=gn.compute_auroc(ATK_STEP, STEPS),
        mh=mh.compute_auroc(ATK_STEP, STEPS),
        gv=gv.compute_auroc(ATK_STEP, STEPS),
    )


def main():
    for attack in ATTACKS:
        print(f"\n=== {attack} ({SEEDS} seeds) ===")
        rows = []
        for seed in range(SEEDS):
            r = run_one(attack, seed)
            rows.append(r)
            print(f"  seed={seed}  layerwise={r['layerwise']:.3f}  top_groups={r['top_groups']}  "
                  f"GN={r['gn']:.3f}  MH={r['mh']:.3f}  GV={r['gv']:.3f}")
        print(f"  MEAN  layerwise={np.nanmean([r['layerwise'] for r in rows]):.3f}  "
              f"GN={np.mean([r['gn'] for r in rows]):.3f}  "
              f"MH={np.mean([r['mh'] for r in rows]):.3f}  "
              f"GV={np.mean([r['gv'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
