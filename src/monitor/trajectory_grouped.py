"""
trajectory_grouped.py — Shape-grouped variant of TrajectoryMonitor.

Hypothesis under test (paper/TAE2026_OTSD.tex Sec. 8, limitation (1)):
curvature-only significantly loses to Mahalanobis and GradVar on
CIFAR-10/ResNet-18 despite winning at SmallCNN scale. TrajectoryMonitor
flattens EVERY parameter (conv weights, BatchNorm affine, biases) into one
vector before computing curvature. At ResNet-18 scale, that vector mixes
huge conv weight tensors with tiny BatchNorm gamma/beta vectors of wildly
different natural scale, so the aggregate vector's norm is dominated by
the largest tensors -- diluting an attack's effect on everything else.
This is the same class of bug the calibration fix addressed (combining
differently-scaled raw signals before normalizing), one level up: in how
the curvature signal itself is constructed, not just in how detectors are
compared.

Fix under test: split parameters into two groups by tensor rank --
`weight` (ndim>=2: conv/linear weight matrices) and `affine` (ndim<=1:
biases, BatchNorm gamma/beta) -- compute curvature/smoothness/divergence
independently per group instead of one global flattened score. Each
group's raw score is z-scored against its own CalibratedEWMA baseline
(GroupedOTSDDetector, detector_grouped.py) and fused via max, so an
attack's effect on either group can trigger regardless of how it compares
in raw magnitude to the other.

This is exploratory: reported honestly whether it helps or not, on the
same protocol as every other result in this paper.
"""
from __future__ import annotations
import collections
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from .trajectory import TrajectoryMonitorConfig, CurvatureStats

GroupName = str


class GroupedTrajectoryMonitor:
    """
    Same curvature/smoothness/divergence construct as TrajectoryMonitor,
    computed independently per parameter-shape group instead of on one
    flattened vector of all parameters.

    Usage::

        mon = GroupedTrajectoryMonitor(TrajectoryMonitorConfig())
        for step in range(T):
            ...
            optimizer.step()
            stats = mon.update(step, list(model.parameters()))
            # stats: dict {"weight": CurvatureStats, "affine": CurvatureStats}
    """

    GROUPS = ("weight", "affine")

    def __init__(self, config: TrajectoryMonitorConfig | None = None):
        self.cfg = config or TrajectoryMonitorConfig()
        maxlen = self.cfg.window_size + self.cfg.lag_tau + 4
        self._bufs: Dict[GroupName, collections.deque] = {
            g: collections.deque(maxlen=maxlen) for g in self.GROUPS
        }
        self._history: Dict[GroupName, List[CurvatureStats]] = {g: [] for g in self.GROUPS}

    # ------------------------------------------------------------------
    def update(self, step: int, params: List[torch.nn.Parameter]) -> Optional[Dict[GroupName, CurvatureStats]]:
        flats = self._flatten_grouped(params)
        out: Dict[GroupName, CurvatureStats] = {}
        any_ready = False

        for g in self.GROUPS:
            buf = self._bufs[g]
            buf.append(flats[g])
            if len(buf) < 3:
                continue
            stats = self._score_group(step, list(buf))
            self._history[g].append(stats)
            out[g] = stats
            any_ready = True

        return out if any_ready else None

    # ------------------------------------------------------------------
    def _score_group(self, step: int, buf: List[torch.Tensor]) -> CurvatureStats:
        cfg = self.cfg
        v_t = buf[-1] - buf[-2]
        v_tm1 = buf[-2] - buf[-3]
        a_t = v_t - v_tm1

        v_norm = float(v_t.norm()) + cfg.eps
        a_norm = float(a_t.norm())
        vtm1_norm = float(v_tm1.norm()) + cfg.eps

        kappa = a_norm / (v_norm ** cfg.velocity_power)
        cos_s = float(torch.dot(v_t, v_tm1)) / (v_norm * vtm1_norm)
        cos_s = float(max(-1.0, min(1.0, cos_s)))

        div = 0.0
        lag = cfg.lag_tau
        if len(buf) >= lag + 2:
            v_lag = buf[-(lag + 1)] - buf[-(lag + 2)]
            vlag_norm = float(v_lag.norm()) + cfg.eps
            if v_norm > cfg.eps and vlag_norm > cfg.eps:
                diff = v_t / v_norm - v_lag / vlag_norm
                div = float(diff.norm())

        score = (cfg.alpha * kappa
                 + (1 - cfg.alpha) * (1 - cos_s)
                 + cfg.beta * div)

        return CurvatureStats(
            step=step, curvature=kappa, velocity_norm=v_norm - cfg.eps,
            smoothness=cos_s, divergence=div, curvature_score=score,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _flatten_grouped(params: List[torch.nn.Parameter]) -> Dict[GroupName, torch.Tensor]:
        weight_parts, affine_parts = [], []
        for p in params:
            t = p.detach().cpu().float().view(-1)
            if p.dim() >= 2:
                weight_parts.append(t)
            else:
                affine_parts.append(t)
        empty = torch.zeros(1)
        return {
            "weight": torch.cat(weight_parts) if weight_parts else empty,
            "affine": torch.cat(affine_parts) if affine_parts else empty,
        }

    def reset(self) -> None:
        for g in self.GROUPS:
            self._bufs[g].clear()
            self._history[g].clear()
