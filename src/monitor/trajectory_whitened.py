"""
trajectory_whitened.py — Per-dimension-whitened variant of TrajectoryMonitor.

Root-cause diagnosis (paper/TAE2026_OTSD.tex Sec. 8, limitation (1)): why do
Mahalanobis and GradVar beat curvature-only at ResNet-18 scale? Looking at
their actual implementations (src/eval/baselines.py):
  - MahalanobisBaseline divides each gradient DIMENSION by its own running
    EWMA variance before computing the distance -- i.e. it whitens per
    dimension, so a naturally-noisy weight doesn't drown out a naturally-
    stable one that just got perturbed.
  - GradVarBaseline uses mean((g - g_prev)**2) -- an INTENSIVE, per-
    dimension-average quantity that doesn't grow with dimension count.
curvature-only uses neither: kappa = ||a_t|| / ||v_t||^p is a raw,
unnormalized, EXTENSIVE L2 norm over whichever parameters are flattened
in. This is the same class of issue the calibration fix addressed
(differently-scaled raw signals must be normalized before being combined)
one level deeper: not just "different statistics need separate
normalization" but "different DIMENSIONS within one statistic do too."
An earlier attempt (param_filter="affine"/"weight", 2-group split) was a
coarse approximation of this and only partially closed the gap (turned a
significant loss into a statistical tie on 2/3 CIFAR-10 attacks, not a
win). This module implements the fix the mechanism actually implies:
per-dimension whitening of the parameter-velocity vector, exactly like
MahalanobisBaseline does for gradients, before computing curvature.

Debugging history (kept because it is itself informative, same spirit as
Sec. 3's calibration-bug writeup): the first two attempts at this file
were themselves buggy in diagnosable ways -- v1 initialized the per-
dimension whitening variance to a hardcoded 1.0, the exact bug the
paper's headline calibration fix addresses, one level deeper; v2 fixed
that but left the OUTER detector's own warmup counting placeholder
`None` returns as raw score 0.0 during this monitor's own startup
latency, so the outer EWMA calibrated on synthetic all-zero data. Both
produced degenerate, suspiciously-identical-across-seeds AUROC (0.200,
then 0.133) rather than merely mediocre numbers -- a useful tell. Fixing
both surfaced a THIRD, more interesting problem, visible only by tracing
the actual per-step signal (scripts/trace_whitened.py): re-whitening
every step with a fast EWMA (rho=0.08) makes the whitening TRANSFORM
itself drift step-to-step, which corrupts the cosine-similarity-based
smoothness/divergence terms even when the raw trajectory direction is
stable -- divergence was already elevated (0.86-0.97) several steps
*before* the attack even started. Mahalanobis never has this problem
because it only ever measures magnitude, never direction. Fix: calibrate
the whitening scale once from warmup, then FREEZE it (`freeze_after_warmup`,
default True) -- a fixed diagonal reweighting cannot introduce spurious
directional drift the way a continuously-updating one does.

Exploratory: reported honestly whether it helps, on the same protocol as
every other result in this paper.
"""
from __future__ import annotations
import collections
from dataclasses import dataclass
from typing import List, Optional

import torch

from .trajectory import TrajectoryMonitorConfig, CurvatureStats


class WhitenedTrajectoryMonitor:
    """
    Same curvature/smoothness/divergence construct as TrajectoryMonitor,
    computed on a per-dimension-whitened velocity vector instead of the
    raw one. Whitening variance is an online EWMA over v_t (the per-step
    parameter change), updated every step -- mirroring MahalanobisBaseline
    exactly, just applied to parameter velocity instead of gradients.

    Usage::

        mon = WhitenedTrajectoryMonitor(TrajectoryMonitorConfig())
        for step in range(T):
            ...
            optimizer.step()
            stats = mon.update(step, list(model.parameters()))
    """

    def __init__(self, config: TrajectoryMonitorConfig | None = None,
                 whiten_decay: float = 0.08, whiten_warmup: int = 5,
                 freeze_after_warmup: bool = True):
        self.cfg = config or TrajectoryMonitorConfig()
        self.whiten_decay = whiten_decay
        self.whiten_warmup = whiten_warmup   # real samples collected before
                                              # whitening starts, so var_v is
                                              # calibrated from data, not a
                                              # hardcoded var=1 prior -- the
                                              # exact bug the paper's own
                                              # calibration fix addressed.
        self.freeze_after_warmup = freeze_after_warmup
        # If True (default, see module docstring), var_v is calibrated once
        # from warmup and then held fixed -- a continuously-updating scale
        # makes the whitening transform itself drift step-to-step, which
        # corrupts the cosine-similarity-based direction terms even when
        # the raw trajectory direction is stable.
        maxlen = self.cfg.window_size + self.cfg.lag_tau + 4
        self._buf: collections.deque = collections.deque(maxlen=maxlen)
        self._history: List[CurvatureStats] = []
        self._mu_v: Optional[torch.Tensor] = None
        self._var_v: Optional[torch.Tensor] = None
        self._prev_flat: Optional[torch.Tensor] = None
        self._warmup_buf: List[torch.Tensor] = []
        self._calibrated = False

    # ------------------------------------------------------------------
    def update(self, step: int, params: List[torch.nn.Parameter]) -> Optional[CurvatureStats]:
        flat = self._flatten(params)

        if self._prev_flat is None:
            self._prev_flat = flat
            return None
        v_raw = flat - self._prev_flat
        self._prev_flat = flat

        if not self._calibrated:
            self._warmup_buf.append(v_raw)
            if len(self._warmup_buf) < self.whiten_warmup:
                return None
            stacked = torch.stack(self._warmup_buf)
            self._mu_v = stacked.mean(dim=0)
            self._var_v = stacked.var(dim=0, unbiased=(len(self._warmup_buf) > 1))
            self._calibrated = True
            self._warmup_buf.clear()

        if not self.freeze_after_warmup:
            rho = self.whiten_decay
            self._mu_v = (1 - rho) * self._mu_v + rho * v_raw
            self._var_v = (1 - rho) * self._var_v + rho * (v_raw - self._mu_v) ** 2

        v_white = v_raw / (self._var_v.sqrt() + self.cfg.eps)
        self._buf.append(v_white)

        if len(self._buf) < 3:
            return None

        buf = list(self._buf)
        v_t = buf[-1]
        v_tm1 = buf[-2]
        a_t = v_t - v_tm1

        v_norm = float(v_t.norm()) + self.cfg.eps
        a_norm = float(a_t.norm())
        vtm1_norm = float(v_tm1.norm()) + self.cfg.eps

        kappa = a_norm / (v_norm ** self.cfg.velocity_power)
        cos_s = float(torch.dot(v_t, v_tm1)) / (v_norm * vtm1_norm)
        cos_s = float(max(-1.0, min(1.0, cos_s)))

        div = 0.0
        lag = self.cfg.lag_tau
        if len(buf) >= lag + 2:
            v_lag = buf[-(lag + 1)]
            vlag_norm = float(v_lag.norm()) + self.cfg.eps
            if v_norm > self.cfg.eps and vlag_norm > self.cfg.eps:
                diff = v_t / v_norm - v_lag / vlag_norm
                div = float(diff.norm())

        score = (self.cfg.alpha * kappa
                 + (1 - self.cfg.alpha) * (1 - cos_s)
                 + self.cfg.beta * div)

        stats = CurvatureStats(
            step=step, curvature=kappa, velocity_norm=v_norm - self.cfg.eps,
            smoothness=cos_s, divergence=div, curvature_score=score,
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
        self._mu_v = None
        self._var_v = None
        self._prev_flat = None
        self._warmup_buf.clear()
        self._calibrated = False
