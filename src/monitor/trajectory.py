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
    window_size: int   = 8
    lag_tau:     int   = 4
    alpha:       float = 0.5   # curvature vs smoothness weight
    beta:        float = 0.3   # divergence weight
    eps:         float = 1e-8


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

        kappa = a_norm / (v_norm ** 2)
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
    @staticmethod
    def _flatten(params: List[torch.nn.Parameter]) -> torch.Tensor:
        return torch.cat([p.detach().cpu().float().view(-1) for p in params])

    def get_history(self) -> List[CurvatureStats]:
        return list(self._history)

    def reset(self) -> None:
        self._buf.clear()
        self._history.clear()
