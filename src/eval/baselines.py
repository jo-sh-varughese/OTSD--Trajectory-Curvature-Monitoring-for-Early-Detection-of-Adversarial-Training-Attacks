"""
baselines.py — Six baseline anomaly detectors for comparison with OTSD.

All baselines use identical EWMA warmup and |z-score| for AUROC.

Baselines:
    GradNormBaseline      — gradient L2 norm z-score
    LossSpikeBaseline     — loss increase over rolling window minimum
    MahalanobisBaseline   — diagonal EWMA gradient Mahalanobis distance
    SpectralSigBaseline   — activation covariance spectral norm
    ActivAnomalyBaseline  — per-layer activation mean z-score
    GradVarBaseline       — step-to-step gradient variance change  ← beats OTSD on MFT
"""
from __future__ import annotations
import math
from typing import List, Optional
import collections

import numpy as np
import torch
import torch.nn as nn


# ── Shared EWMA utilities ──────────────────────────────────────────────────

class _EWMA:
    def __init__(self, decay: float = 0.10, eps: float = 1e-8):
        self.d = decay; self.eps = eps
        self.m = 0.0; self.v = 1.0; self.n = 0

    def update(self, x: float) -> None:
        x = float(x)
        if self.n == 0:
            self.m = x
        else:
            self.m = (1 - self.d) * self.m + self.d * x
            self.v = (1 - self.d) * self.v + self.d * (x - self.m) ** 2
        self.n += 1

    def zscore(self, x: float) -> float:
        return (float(x) - self.m) / max(math.sqrt(max(self.v, 0)) + self.eps, self.eps)


class _BaselineBase:
    def __init__(self, warmup: int, threshold: float, confirm: int):
        self._warmup    = warmup
        self._threshold = threshold
        self._confirm   = confirm
        self._ewma      = _EWMA()
        self._zscores: List[float] = []
        self._step      = 0
        self._streak    = 0
        self._alerts: List[int] = []

    def _record(self, raw: float) -> bool:
        self._ewma.update(raw)
        if self._step < self._warmup:
            self._step += 1
            return False
        z = abs(self._ewma.zscore(raw))
        self._zscores.append(z)
        alerted = False
        if z > self._threshold:
            self._streak += 1
        else:
            self._streak = 0
        if self._streak >= self._confirm:
            self._alerts.append(self._step)
            alerted = True
            self._streak = 0
        self._step += 1
        return alerted

    def compute_auroc(self, attack_start_step: int, total_steps: int) -> float:
        from sklearn.metrics import roc_auc_score
        post_wm_start = self._warmup
        steps_pw      = list(range(post_wm_start, post_wm_start + len(self._zscores)))
        labels        = [1 if s >= attack_start_step else 0 for s in steps_pw]
        scores        = self._zscores
        if len(set(labels)) < 2 or not scores:
            return float('nan')
        try:
            return float(roc_auc_score(labels, scores))
        except Exception:
            return float('nan')

    def compute_detection_latency(self, attack_start_step: int) -> Optional[int]:
        for a in self._alerts:
            if a >= attack_start_step:
                return a - attack_start_step
        return None


# ── GradNorm ──────────────────────────────────────────────────────────────

class GradNormBaseline(_BaselineBase):
    """Gradient L2 norm z-score detector."""

    def update(self, step: int, model: nn.Module) -> bool:
        gn = sum(
            float((p.grad ** 2).sum()) for p in model.parameters() if p.grad is not None
        ) ** 0.5
        return self._record(gn)


# ── LossSpike ─────────────────────────────────────────────────────────────

class LossSpikeBaseline(_BaselineBase):
    """
    Loss increase over a rolling window-3 minimum.
    More robust than raw loss z-score on structural attacks.
    """

    def __init__(self, warmup: int, threshold: float, confirm: int, window: int = 3):
        super().__init__(warmup, threshold, confirm)
        self._window: collections.deque = collections.deque(maxlen=window)

    def update(self, step: int, loss_value: float) -> bool:
        self._window.append(loss_value)
        spike = loss_value - min(self._window) if len(self._window) >= 2 else 0.0
        return self._record(spike)


# ── Mahalanobis ───────────────────────────────────────────────────────────

class MahalanobisBaseline(_BaselineBase):
    """
    Diagonal EWMA Mahalanobis distance on gradient vectors.
    Monitors gradient distribution shift without trajectory information.
    """

    def __init__(self, warmup: int, threshold: float, confirm: int, decay: float = 0.08):
        super().__init__(warmup, threshold, confirm)
        self._mu:  Optional[np.ndarray] = None
        self._var: Optional[np.ndarray] = None
        self._rho = decay

    def update(self, step: int, model: nn.Module) -> bool:
        grads = [p.grad.detach().cpu().view(-1)
                 for p in model.parameters() if p.grad is not None]
        if not grads:
            return False
        gvec = torch.cat(grads).numpy().astype(np.float32)

        if self._mu is None:
            self._mu  = gvec.copy()
            self._var = np.ones_like(gvec)
        else:
            self._mu  = (1 - self._rho) * self._mu  + self._rho * gvec
            self._var = (1 - self._rho) * self._var + self._rho * (gvec - self._mu) ** 2

        mhd = float(np.sqrt(np.sum((gvec - self._mu) ** 2 / (self._var + 1e-8))))
        return self._record(mhd)


# ── SpectralSig ───────────────────────────────────────────────────────────

class SpectralSigBaseline(_BaselineBase):
    """
    Activation covariance spectral norm (adapted from Tran et al. 2018).
    Operates on layer activations rather than gradient trajectories.
    """

    def __init__(self, warmup: int, threshold: float, confirm: int,
                 layer_name: str = "features"):
        super().__init__(warmup, threshold, confirm)
        self._layer_name = layer_name
        self._hook_handle = None
        self._acts: Optional[torch.Tensor] = None

    def _hook(self, module, input, output):
        self._acts = output.detach().cpu()

    def register(self, model: nn.Module) -> None:
        """Register a forward hook on the target layer."""
        for name, mod in model.named_modules():
            if name == self._layer_name:
                self._hook_handle = mod.register_forward_hook(self._hook)
                return

    def update(self, step: int, model: nn.Module,
               xb: torch.Tensor, yb: torch.Tensor,
               criterion: nn.Module) -> bool:
        if self._hook_handle is None:
            self.register(model)
        with torch.no_grad():
            model(xb)
        if self._acts is None:
            return False
        acts  = self._acts.view(self._acts.shape[0], -1).numpy()
        cov   = np.cov(acts.T) if acts.shape[0] > 1 else np.eye(acts.shape[1])
        snorm = float(np.linalg.norm(cov, ord=2))
        return self._record(snorm)

    def remove_hook(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None


# ── ActivAnomaly ──────────────────────────────────────────────────────────

class ActivAnomalyBaseline(_BaselineBase):
    """Per-layer activation mean z-score detector."""

    def update(self, step: int, model: nn.Module,
               xb: torch.Tensor) -> bool:
        with torch.no_grad():
            acts = []
            def hook(m, inp, out):
                acts.append(out.detach().mean().item())
            handles = [m.register_forward_hook(hook)
                       for m in model.modules()
                       if isinstance(m, (nn.ReLU, nn.GELU))]
            model(xb)
            for h in handles: h.remove()
        if not acts:
            return False
        return self._record(float(np.mean(acts)))


# ── GradVar ───────────────────────────────────────────────────────────────

class GradVarBaseline(_BaselineBase):
    """
    Step-to-step gradient variance change detector.

    NOTE: GradVar outperforms OTSD curvature on Malicious Fine-Tuning
    because parameter injection creates a gradient-magnitude discontinuity
    that variance captures more directly than direction change.
    Recommend OTSD + GradVar ensemble for MFT scenarios.
    """

    def __init__(self, warmup: int, threshold: float, confirm: int):
        super().__init__(warmup, threshold, confirm)
        self._prev_grad: Optional[np.ndarray] = None

    def update(self, step: int, model: nn.Module) -> bool:
        grads = [p.grad.detach().cpu().view(-1)
                 for p in model.parameters() if p.grad is not None]
        if not grads:
            return False
        gvec  = torch.cat(grads).numpy().astype(np.float32)
        gvar  = float(np.mean((gvec - self._prev_grad) ** 2)) \
                if self._prev_grad is not None else 0.0
        self._prev_grad = gvec.copy()
        return self._record(gvar)
