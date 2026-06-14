"""
detector.py — EWMA sequential test that fuses curvature and spectral scores.

Builds a stable baseline on warmup steps, then alerts when
|z-score| > tau for n_conf consecutive steps.

Bug note: Earlier versions mixed raw warmup scores with post-warmup z-scores
in compute_auroc(), artificially depressing AUROC by ~0.5.
Fixed: warmup steps are excluded from AUROC computation entirely.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Optional

from .trajectory import CurvatureStats
from .spectral   import SpectralStats


@dataclass
class DetectorConfig:
    warmup_steps:    int   = 8
    alert_threshold: float = 1.8
    confirm_steps:   int   = 1      # consecutive exceedances before alert
    fusion_lambda:   float = 1.0    # 1.0 = curvature only (recommended)
    ewma_decay:      float = 0.10
    eps:             float = 1e-8


@dataclass
class DetectorState:
    step:             int
    raw_score:        float
    normalized_score: float
    in_warmup:        bool
    alerted:          bool


class OTSDDetector:
    """
    Fuses curvature and spectral scores via EWMA and raises alerts.

    Recommended config: fusion_lambda=1.0 (curvature only) until
    GPU-grade spectral monitoring (n_samples>=8) is available.

    Usage::

        det = OTSDDetector(DetectorConfig(warmup_steps=8, threshold=1.8))
        for step in range(T):
            curv_stats   = tmon.update(step, model.parameters())
            spec_stats   = smon.step(step, ...)  # optional
            det.update(step, curv_stats, spec_stats)

        auroc = det.compute_auroc(attack_start_step=20, total_steps=T)
    """

    def __init__(self, config: DetectorConfig | None = None):
        self.cfg     = config or DetectorConfig()
        self._mu     = 0.0
        self._var    = 1.0
        self._n      = 0
        self._streak = 0
        self._history: List[DetectorState] = []

    # ------------------------------------------------------------------
    def update(
        self,
        step:       int,
        curv_stats: Optional[CurvatureStats],
        spec_stats: Optional[SpectralStats] = None,
    ) -> bool:
        """Returns True if an alert is raised at this step."""
        c = curv_stats.curvature_score if curv_stats else 0.0
        s = spec_stats.spectral_score  if spec_stats else 0.0

        lam   = self.cfg.fusion_lambda
        raw   = lam * c + (1 - lam) * s
        in_wm = self._n < self.cfg.warmup_steps

        # Update EWMA
        if self._n == 0:
            self._mu = raw
        else:
            rho       = self.cfg.ewma_decay
            self._mu  = (1 - rho) * self._mu  + rho * raw
            self._var = (1 - rho) * self._var + rho * (raw - self._mu) ** 2
        self._n += 1

        z_norm   = (raw - self._mu) / (math.sqrt(max(self._var, 0)) + self.cfg.eps)
        abs_z    = abs(z_norm)

        alerted = False
        if not in_wm:
            if abs_z > self.cfg.alert_threshold:
                self._streak += 1
            else:
                self._streak  = 0
            if self._streak >= self.cfg.confirm_steps:
                alerted = True
                self._streak = 0

        self._history.append(DetectorState(
            step=step, raw_score=raw, normalized_score=abs_z,
            in_warmup=in_wm, alerted=alerted,
        ))
        return alerted

    # ------------------------------------------------------------------
    def compute_auroc(self, attack_start_step: int, total_steps: int) -> float:
        """
        AUROC treating each post-warmup step as a binary classification.
        Positive class = step >= attack_start_step.

        NOTE: warmup steps are EXCLUDED — they use raw scores on a different
        scale from post-warmup z-scores, so including them depresses AUROC.
        """
        from sklearn.metrics import roc_auc_score

        post = [s for s in self._history if not s.in_warmup]
        if len(post) < 2:
            return float('nan')

        scores = [s.normalized_score for s in post]
        labels = [1 if s.step >= attack_start_step else 0 for s in post]

        if len(set(labels)) < 2:
            return float('nan')
        try:
            return float(roc_auc_score(labels, scores))
        except Exception:
            return float('nan')

    def compute_detection_latency(self, attack_start_step: int) -> Optional[int]:
        """Steps from attack onset to first alert (None if never alerted)."""
        for s in self._history:
            if s.alerted and s.step >= attack_start_step:
                return s.step - attack_start_step
        return None

    def false_positive_rate(self, attack_start_step: int) -> float:
        """Fraction of post-warmup benign steps that triggered an alert."""
        benign = [s for s in self._history
                  if not s.in_warmup and s.step < attack_start_step]
        if not benign:
            return 0.0
        return sum(1 for s in benign if s.normalized_score > self.cfg.alert_threshold) / len(benign)

    def get_history(self) -> List[DetectorState]:
        return list(self._history)

    def reset(self) -> None:
        self._mu = 0.0; self._var = 1.0; self._n = 0; self._streak = 0
        self._history.clear()
