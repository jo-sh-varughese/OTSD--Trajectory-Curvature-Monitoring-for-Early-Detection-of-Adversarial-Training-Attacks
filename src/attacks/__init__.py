"""
OTSD attack implementations for training-time adversarial attacks.

Attacks:
    LabelPoisoning          — corrupts per-batch labels at a fixed rate
    AdaptiveLabelPoisoning  — linearly ramps poison rate over N steps
    GradientInversionSim    — rank-3 structured gradient perturbation
    MaliciousFineTuning     — parameter injection + label relabelling
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


# ── Config dataclasses ────────────────────────────────────────────────────

@dataclass
class PoisonConfig:
    poison_rate:        float = 0.50
    attack_start_step:  int   = 20
    num_classes:        int   = 10
    seed:               int   = 0


@dataclass
class GradInvConfig:
    attack_start_step:  int   = 20
    perturbation_scale: float = 0.28   # conservative lower bound
    rank:               int   = 3
    seed:               int   = 0


@dataclass
class MaliciousFTConfig:
    attack_start_step:  int   = 20
    perturbation_scale: float = 0.06   # 6% of param norm
    relabel_rate:       float = 0.60
    num_classes:        int   = 10
    seed:               int   = 0


# ── Label Poisoning ───────────────────────────────────────────────────────

class LabelPoisoning:
    """
    Randomly relabels `poison_rate` fraction of labels per batch
    from `attack_start_step` onward.

    Example::

        atk = LabelPoisoning(PoisonConfig(poison_rate=0.50, attack_start_step=20))
        for step, (x, y) in enumerate(loader):
            y = atk.apply(y, step)   # corrupts y in-place (cloned)
    """

    def __init__(self, config: PoisonConfig):
        self.cfg = config
        self.rng = np.random.RandomState(config.seed)

    def apply(self, labels: torch.Tensor, step: int) -> torch.Tensor:
        if step < self.cfg.attack_start_step:
            return labels
        labels = labels.clone()
        nc     = self.cfg.num_classes
        mask   = self.rng.random(len(labels)) < self.cfg.poison_rate
        for i in np.where(mask)[0]:
            choices     = [c for c in range(nc) if c != int(labels[i])]
            labels[i]   = int(self.rng.choice(choices))
        return labels


class AdaptiveLabelPoisoning:
    """
    Label poisoning with a linear ramp-up over `ramp_steps`.
    Designed to suppress the curvature onset spike.

    poison_rate(t) = base_rate * min(1, (t - atk_start) / ramp_steps)
    """

    def __init__(self, config: PoisonConfig, ramp_steps: int = 50):
        self.cfg       = config
        self.ramp_steps= ramp_steps
        self.rng       = np.random.RandomState(config.seed)

    def apply(self, labels: torch.Tensor, step: int) -> torch.Tensor:
        if step < self.cfg.attack_start_step:
            return labels
        elapsed = step - self.cfg.attack_start_step
        rate    = self.cfg.poison_rate * min(1.0, elapsed / max(1, self.ramp_steps))
        if rate < 1e-6:
            return labels
        labels = labels.clone()
        nc     = self.cfg.num_classes
        mask   = self.rng.random(len(labels)) < rate
        for i in np.where(mask)[0]:
            choices   = [c for c in range(nc) if c != int(labels[i])]
            labels[i] = int(self.rng.choice(choices))
        return labels


def make_adaptive_attacker(ramp_steps: int, **kwargs) -> AdaptiveLabelPoisoning:
    """Convenience factory: make_adaptive_attacker(50, poison_rate=0.5, ...)"""
    return AdaptiveLabelPoisoning(PoisonConfig(**kwargs), ramp_steps=ramp_steps)


# ── Gradient Inversion Proxy ──────────────────────────────────────────────

class GradientInversionSim:
    """
    Simulates gradient-inversion attack via rank-3 structured perturbation:

        δg = B (Bᵀg) · σ,   B ∈ R^{d×3} orthonormal

    This replicates the key spectral footprint of real DLG/iDLG attacks
    (elevated singular values in a fixed low-rank subspace) without
    per-step data reconstruction. Scale 0.28 is a conservative lower bound
    on real GI perturbation magnitudes.

    Example::

        atk = GradientInversionSim(GradInvConfig())
        ...
        loss.backward()
        atk.apply_to_gradients(model.parameters(), step)
        optimizer.step()
    """

    def __init__(self, config: GradInvConfig):
        self.cfg   = config
        self._B: Optional[torch.Tensor] = None   # lazy-init on first call

    def apply_to_gradients(
        self,
        params: "Iterable[nn.Parameter]",
        step:   int,
    ) -> None:
        if step < self.cfg.attack_start_step:
            return

        params = list(params)
        flat   = [p.grad.view(-1) for p in params if p.grad is not None]
        if not flat:
            return

        g = torch.cat(flat)
        d = g.numel()

        if self._B is None or self._B.shape[0] != d:
            torch.manual_seed(self.cfg.seed)
            B, _ = torch.linalg.qr(torch.randn(d, self.cfg.rank))
            self._B = B

        perturb = (self._B @ (self._B.T @ g)) * self.cfg.perturbation_scale

        idx = 0
        for p in params:
            if p.grad is None:
                continue
            n = p.numel()
            p.grad.data.add_(perturb[idx : idx + n].view(p.shape))
            idx += n


# ── Malicious Fine-Tuning ─────────────────────────────────────────────────

class MaliciousFineTuning:
    """
    Two-stage attack:
      1. Gaussian parameter injection at attack_start_step (once).
      2. Label relabelling at `relabel_rate` per batch from that step.

    Example::

        atk = MaliciousFineTuning(MaliciousFTConfig())
        for step, (x, y) in enumerate(loader):
            atk.activate(step, model)          # injects params if needed
            y = atk.apply_relabeling(y, step)  # corrupts labels
    """

    def __init__(self, config: MaliciousFTConfig):
        self.cfg       = config
        self.rng       = np.random.RandomState(config.seed)
        self._injected = False

    def activate(self, step: int, model: nn.Module) -> None:
        """Inject Gaussian noise into parameters at attack onset (once)."""
        if step < self.cfg.attack_start_step or self._injected:
            return
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    noise = torch.randn_like(p) * float(p.data.norm()) * self.cfg.perturbation_scale
                    p.data.add_(noise)
        self._injected = True

    def apply_relabeling(self, labels: torch.Tensor, step: int) -> torch.Tensor:
        if step < self.cfg.attack_start_step:
            return labels
        labels = labels.clone()
        nc     = self.cfg.num_classes
        mask   = self.rng.random(len(labels)) < self.cfg.relabel_rate
        for i in np.where(mask)[0]:
            choices   = [c for c in range(nc) if c != int(labels[i])]
            labels[i] = int(self.rng.choice(choices))
        return labels
