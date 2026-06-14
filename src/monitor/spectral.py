"""
spectral.py — Gradient-covariance spectral drift monitor.

Uses randomised SVD on per-sample gradient matrix G_t ∈ R^{d×B}.
Cost: O(dBk + Bk²) per spectral step.

IMPORTANT: needs n_samples >= 8 for reliable AUROC.
At n_samples=2 the rank-2 matrix gives near-random covariance estimates.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass
class SpectralMonitorConfig:
    rank_k:         int   = 6
    grad_cov_freq:  int   = 5      # run every N steps
    n_samples:      int   = 8      # per-sample gradients to collect
    gamma:          float = 0.5    # drift vs entropy weight
    eps:            float = 1e-8


@dataclass
class SpectralStats:
    step:           int
    eigenvalues:    List[float]
    spectral_drift: float
    entropy:        float
    spectral_score: float   # = gamma*drift + (1-gamma)*(1 - H_norm)


class SpectralMonitor:
    """
    Monitors gradient-covariance spectral drift.

    Usage::

        smon = SpectralMonitor(SpectralMonitorConfig(n_samples=16))
        # inside training loop, AFTER loss.backward():
        stats = smon.step(step, model=model, criterion=criterion, xb=xb, yb=yb)
    """

    def __init__(self, config: SpectralMonitorConfig | None = None):
        self.cfg    = config or SpectralMonitorConfig()
        self._prev_eigs: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    def step(
        self,
        step:      int,
        model:     nn.Module,
        criterion: nn.Module,
        xb:        torch.Tensor,
        yb:        torch.Tensor,
    ) -> Optional[SpectralStats]:
        """Call every cfg.grad_cov_freq steps."""
        if step % self.cfg.grad_cov_freq != 0:
            return None

        G = self._collect_grad_matrix(model, criterion, xb, yb)
        if G is None:
            return None

        k_ = min(self.cfg.rank_k, G.shape[1], G.shape[0])
        try:
            _, s, _ = torch.linalg.svd(G, full_matrices=False)
            eigs    = (s[:k_] ** 2).numpy().astype(float)
        except Exception:
            return None

        total = float(eigs.sum())
        if total < self.cfg.eps:
            return None

        p     = eigs / total
        H_raw = -float(np.sum(p * np.log(p + self.cfg.eps)))
        H_max = math.log(k_) if k_ > 1 else 1.0
        H_norm= H_raw / H_max   # normalised to [0, 1]

        drift = 0.0
        if self._prev_eigs is not None:
            denom = float(np.linalg.norm(self._prev_eigs)) + self.cfg.eps
            drift = float(np.linalg.norm(eigs - self._prev_eigs)) / denom
        self._prev_eigs = eigs.copy()

        score = self.cfg.gamma * drift + (1 - self.cfg.gamma) * (1 - H_norm)

        return SpectralStats(
            step=step,
            eigenvalues=eigs.tolist(),
            spectral_drift=drift,
            entropy=H_norm,
            spectral_score=score,
        )

    # ------------------------------------------------------------------
    def _collect_grad_matrix(
        self,
        model:     nn.Module,
        criterion: nn.Module,
        xb:        torch.Tensor,
        yb:        torch.Tensor,
    ) -> Optional[torch.Tensor]:
        params = [p for p in model.parameters() if p.requires_grad]
        d      = sum(p.numel() for p in params)
        n      = min(self.cfg.n_samples, xb.shape[0])

        G = torch.zeros(d, n)
        for i in range(n):
            model.zero_grad()
            loss = criterion(model(xb[i:i+1]), yb[i:i+1])
            loss.backward()
            grads = [
                p.grad.detach().cpu().view(-1)
                for p in params
                if p.grad is not None
            ]
            if not grads:
                model.zero_grad()
                return None
            G[:, i] = torch.cat(grads)

        model.zero_grad()
        return G

    def reset(self) -> None:
        self._prev_eigs = None
