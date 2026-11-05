#!/usr/bin/env python3
"""
trace_hypotheses.py — Test two structural hypotheses for why curvature-only
loses to Mahalanobis/GradVar at ResNet-18 scale, both distinct from the
affine-only / whitening / beta=0 attempts already tried (which all reweight
the SAME signal, theta_t - theta_{t-1}):

  Hypothesis A: momentum(0.9) smooths the gradient into a ~10-step-lagged
  parameter trajectory, diluting an attack's instantaneous signature before
  it reaches Delta-theta. Test: compute curvature on the raw per-step
  GRADIENT sequence (captured pre-opt.step(), same point Mahalanobis/GradVar
  read from) instead of the parameter-update sequence.

  Hypothesis B: attack signal concentrates in the final layer (consistent
  with Tran et al. 2018, cited in this paper's own Related Work, which
  found backdoor signal concentrates in final-layer representations).
  Test: compute curvature using ONLY the classifier head's parameters
  (fc.weight, fc.bias for this ResNet-18) instead of all parameters.

3-seed pilot, single worst-case attack (malicious_ft) first.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn
import collections

from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig, OTSDDetector, DetectorConfig
from src.attacks import (LabelPoisoning, PoisonConfig,
                          GradientInversionSim, GradInvConfig,
                          MaliciousFineTuning, MaliciousFTConfig)
from src.eval.baselines import GradNormBaseline, MahalanobisBaseline, GradVarBaseline
from scripts.run_real_data_experiment import cifar_resnet18, get_loader

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ATTACKS = sys.argv[2:] if len(sys.argv) > 2 else ["malicious_ft"]
WARMUP, STEPS, ATK_STEP, THRESHOLD = 6, 30, 15, 1.8
BATCH_SIZE, N_SUBSET, LR = 32, 2000, 0.02


class GradientTrajectoryMonitor:
    """Hypothesis A: same curvature/smoothness/divergence CONSTRUCT as
    TrajectoryMonitor, but computed on the raw per-step GRADIENT sequence
    (captured before opt.step(), same point Mahalanobis/GradVar read from)
    instead of the momentum-filtered parameter-update sequence."""

    def __init__(self, cfg: TrajectoryMonitorConfig):
        self.cfg = cfg
        maxlen = cfg.window_size + cfg.lag_tau + 4
        self._buf = collections.deque(maxlen=maxlen)

    def update(self, step, grads_flat):
        self._buf.append(grads_flat)
        if len(self._buf) < 3:
            return None
        buf = list(self._buf)
        v_t, v_tm1 = buf[-1], buf[-2]
        a_t = v_t - v_tm1
        v_norm = float(v_t.norm()) + self.cfg.eps
        a_norm = float(a_t.norm())
        vtm1_norm = float(v_tm1.norm()) + self.cfg.eps
        kappa = a_norm / (v_norm ** self.cfg.velocity_power)
        cos_s = float(torch.dot(v_t, v_tm1)) / (v_norm * vtm1_norm)
        cos_s = float(max(-1.0, min(1.0, cos_s)))
        div = 0.0
        lag = self.cfg.lag_tau
        if len(buf) >= lag + 1:
            v_lag = buf[-(lag + 1)]
            vlag_norm = float(v_lag.norm()) + self.cfg.eps
            if v_norm > self.cfg.eps and vlag_norm > self.cfg.eps:
                diff = v_t / v_norm - v_lag / vlag_norm
                div = float(diff.norm())
        score = (self.cfg.alpha * kappa + (1 - self.cfg.alpha) * (1 - cos_s) + self.cfg.beta * div)
        from src.monitor.trajectory import CurvatureStats
        return CurvatureStats(step=step, curvature=kappa, velocity_norm=v_norm - self.cfg.eps,
                               smoothness=cos_s, divergence=div, curvature_score=score)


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

    cfg = TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=0.3)

    # Hypothesis A: gradient-trajectory curvature
    gmon = GradientTrajectoryMonitor(cfg)
    gdet = OTSDDetector(DetectorConfig(warmup_steps=WARMUP, alert_threshold=THRESHOLD, confirm_steps=1))

    # Hypothesis B: last-layer-only (fc) curvature, standard param-trajectory construct
    lmon = TrajectoryMonitor(cfg)
    ldet = OTSDDetector(DetectorConfig(warmup_steps=WARMUP, alert_threshold=THRESHOLD, confirm_steps=1))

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

        # Hypothesis A: raw gradients, pre-opt.step()
        grads_flat = torch.cat([p.grad.detach().cpu().float().view(-1)
                                 for p in model.parameters() if p.grad is not None])
        gs = gmon.update(step, grads_flat)
        gdet.update(step, gs)

        if isinstance(atk, GradientInversionSim):
            atk.apply_to_gradients(list(model.parameters()), step)
        opt.step()

        # Hypothesis B: last-layer-only params, post-opt.step()
        ls = lmon.update(step, list(model.fc.parameters()))
        ldet.update(step, ls)

    return dict(
        grad_traj=gdet.compute_auroc(ATK_STEP, STEPS),
        last_layer=ldet.compute_auroc(ATK_STEP, STEPS),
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
            print(f"  seed={seed}  grad_traj={r['grad_traj']:.3f}  last_layer={r['last_layer']:.3f}  "
                  f"GN={r['gn']:.3f}  MH={r['mh']:.3f}  GV={r['gv']:.3f}")
        print(f"  MEAN  grad_traj={np.nanmean([r['grad_traj'] for r in rows]):.3f}  "
              f"last_layer={np.nanmean([r['last_layer'] for r in rows]):.3f}  "
              f"GN={np.mean([r['gn'] for r in rows]):.3f}  "
              f"MH={np.mean([r['mh'] for r in rows]):.3f}  "
              f"GV={np.mean([r['gv'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
