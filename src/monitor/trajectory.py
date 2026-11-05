"""
trajectory.py — Discrete trajectory curvature monitor.

Computes O(d) curvature score from consecutive parameter updates.
No matrix products required.
"""
from __future__ import annotations
import math
import collections
from dataclasses import dataclass, field
from typing import List, Optional

import torch


@dataclass
class TrajectoryMonitorConfig:
    window_size:    int   = 8
    lag_tau:        int   = 4
    alpha:          float = 0.5   # curvature vs smoothness weight
    beta:           float = 0.3   # divergence weight
    eps:            float = 1e-8
    velocity_power: float = 2.0   # kappa = |a| / (|v|^velocity_power + eps)
    # NOTE: velocity_power=2.0 (the original Frenet-Serret-style curvature)
    # divides by the SQUARE of the velocity norm. A large attack-induced
    # velocity spike (e.g. parameter injection) inflates |v| and therefore
    # *suppresses* kappa via this squared term at exactly the step the
    # attack should be most visible -- self-cancelling signal at the
    # moment of onset. velocity_power=1.0 (linear normalization) or 0.0
    # (unnormalized |a|) are tested as alternatives; see
    # scripts/run_curvature_variants.py.
    param_filter:   Optional[str] = None
    # None (default) = flatten every parameter, as originally shipped.
    # "affine" = only ndim<=1 tensors (BatchNorm gamma/beta, biases).
    # "weight" = only ndim>=2 tensors (conv/linear weight matrices).
    # Motivated by the CIFAR-10/ResNet-18 finding (paper Sec. 8, limitation
    # (1)): flattening ALL parameters mixes huge weight tensors with tiny
    # affine ones, so the aggregate vector's norm is dominated by whichever
    # tensors are largest, diluting an attack's effect on everything else
    # -- the same class of issue the calibration fix addressed, one level
    # up. "affine" is exploratory; see scripts/pilot_grouped_cifar.py.
    kappa_clip:     Optional[float] = None
    # None (default) = no clipping, as originally shipped. When set, caps
    # kappa at this value before it enters curvature_score. Added to test
    # paper/TMLR_OTSD.tex Sec. 6.6's disclosed concern that part of
    # CUSUM's CIFAR-10/ResNet-18 malicious-FT win is entangled with a
    # numerical outlier: kappa = |a_t| / |v_t|^p blows up whenever a
    # near-zero-norm v_t lands in the denominator, which is a division
    # artifact, not evidence of attack-induced curvature. Clipping bounds
    # that artifact's contribution to CUSUM's accumulated sum without
    # changing the score's typical (non-outlier) scale.


@dataclass
class CurvatureStats:
    step:             int
    curvature:        float
    velocity_norm:    float
    smoothness:       float
    divergence:       float
    curvature_score:  float   # = alpha*kappa + (1-alpha)*(1-S) + beta*div


class TrajectoryMonitor:
    """
    Monitors the curvature of the optimisation trajectory in parameter space.

    Usage::

        monitor = TrajectoryMonitor(TrajectoryMonitorConfig())
        for step, batch in enumerate(loader):
            ...
            optimizer.step()
            stats = monitor.update(step, list(model.parameters()))
            if stats:
                print(stats.curvature_score)
    """

    def __init__(self, config: TrajectoryMonitorConfig | None = None):
        self.cfg = config or TrajectoryMonitorConfig()
        maxlen   = self.cfg.window_size + self.cfg.lag_tau + 4
        self._buf: collections.deque[torch.Tensor] = collections.deque(maxlen=maxlen)
        self._history: List[CurvatureStats] = []

    # ------------------------------------------------------------------
    def update(self, step: int, params: List[torch.nn.Parameter]) -> Optional[CurvatureStats]:
        """Call once per training step AFTER optimizer.step()."""
        flat = self._flatten(params)
        self._buf.append(flat)

        if len(self._buf) < 3:
            return None

        buf = list(self._buf)
        v_t   = buf[-1] - buf[-2]
        v_tm1 = buf[-2] - buf[-3]
        a_t   = v_t - v_tm1

        v_norm   = float(v_t.norm())   + self.cfg.eps
        a_norm   = float(a_t.norm())
        vtm1_norm= float(v_tm1.norm()) + self.cfg.eps

        kappa = a_norm / (v_norm ** self.cfg.velocity_power)
        if self.cfg.kappa_clip is not None:
            kappa = min(kappa, self.cfg.kappa_clip)
        cos_s = float(torch.dot(v_t, v_tm1)) / (v_norm * vtm1_norm)
        cos_s = float(max(-1.0, min(1.0, cos_s)))

        # Lag divergence: how much current direction differs from lag steps ago
        div = 0.0
        lag = self.cfg.lag_tau
        if len(buf) >= lag + 2:
            v_lag    = buf[-(lag + 1)] - buf[-(lag + 2)]
            vlag_norm= float(v_lag.norm()) + self.cfg.eps
            if v_norm > self.cfg.eps and vlag_norm > self.cfg.eps:
                diff = v_t / v_norm - v_lag / vlag_norm
                div  = float(diff.norm())

        score = (self.cfg.alpha * kappa
                 + (1 - self.cfg.alpha) * (1 - cos_s)
                 + self.cfg.beta * div)

        stats = CurvatureStats(
            step=step,
            curvature=kappa,
            velocity_norm=v_norm - self.cfg.eps,
            smoothness=cos_s,
            divergence=div,
            curvature_score=score,
        )
        self._history.append(stats)
        return stats

    # ------------------------------------------------------------------
    def _flatten(self, params: List[torch.nn.Parameter]) -> torch.Tensor:
        pf = self.cfg.param_filter
        if pf == "affine":
            params = [p for p in params if p.dim() <= 1]
        elif pf == "weight":
            params = [p for p in params if p.dim() >= 2]
        if not params:
            return torch.zeros(1)
        return torch.cat([p.detach().cpu().float().view(-1) for p in params])

    def get_history(self) -> List[CurvatureStats]:
        return list(self._history)

    def reset(self) -> None:
        self._buf.clear()
        self._history.clear()
