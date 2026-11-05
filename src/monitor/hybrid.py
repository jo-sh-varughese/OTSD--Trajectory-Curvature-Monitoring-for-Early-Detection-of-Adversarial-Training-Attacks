"""
hybrid.py — Late-fusion detector combining curvature (directional) and
gradient-variance (magnitude) signals at the z-score level.

Motivation: OTSDDetector's existing fusion_lambda mechanism combines raw
scores BEFORE z-scoring (`raw = lam*c + (1-lam)*s`), then normalizes the
combined value against one EWMA baseline. This is an early-fusion design,
and it is broken when the two signals live on different, non-stationary
scales -- curvature is roughly O(1) by construction, while a raw
gradient-variance statistic's scale depends on parameter count and
gradient magnitude. Averaging two differently-scaled raw signals before
normalizing lets whichever signal has larger raw magnitude dominate the
combined value regardless of which one is actually informative at a given
step -- a likely explanation for why the original "OTSD full fusion"
variant underperformed curvature-only despite including strictly more
information.

HybridDetector instead z-scores each signal against its OWN independent
EWMA baseline, THEN combines the two z-scores (max-rule by default: alert
if EITHER signal is anomalous). This is standard late-fusion practice for
heterogeneous-scale anomaly signals and is the natural way to combine
curvature (wins on gradient inversion, ties elsewhere) with a
gradient-variance statistic (wins on label poisoning / malicious
fine-tuning) into one detector, motivated directly by the per-attack
breakdown in paper/TAE2026_OTSD.tex Table 2/3.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

from .trajectory import CurvatureStats
from ._calibration import CalibratedEWMA


@dataclass
class HybridDetectorConfig:
    warmup_steps:    int   = 8
    alert_threshold: float = 1.8
    confirm_steps:   int   = 1
    ewma_decay:      float = 0.10
    eps:             float = 1e-8
    combine:         str   = "max"   # "max" or "mean" of the two z-scores


@dataclass
class HybridState:
    step:             int
    curv_z:           float
    var_z:            float
    combined_z:       float
    in_warmup:        bool
    alerted:          bool


class HybridDetector:
    """
    Late-fusion detector: independent EWMA z-scores for curvature and
    gradient-variance, combined by max (default) or mean, then the same
    consecutive-exceedance alert rule as OTSDDetector.

    Usage::

        det = HybridDetector(HybridDetectorConfig())
        for step in range(T):
            curv_stats = tmon.update(step, model.parameters())
            grad_var   = mean((flat_grad_t - flat_grad_{t-1}) ** 2)  # raw scalar
            det.update(step, curv_stats, grad_var)
    """

    def __init__(self, config: Optional[HybridDetectorConfig] = None):
        self.cfg = config or HybridDetectorConfig()
        self._curv_ewma = CalibratedEWMA(self.cfg.warmup_steps, self.cfg.ewma_decay, self.cfg.eps)
        self._var_ewma  = CalibratedEWMA(self.cfg.warmup_steps, self.cfg.ewma_decay, self.cfg.eps)
        self._n = 0
        self._streak = 0
        self._history: List[HybridState] = []

    def update(self, step: int, curv_stats: Optional[CurvatureStats],
               grad_var_raw: float) -> bool:
        c = curv_stats.curvature_score if curv_stats else 0.0
        curv_z, curv_wm = self._curv_ewma.update(c)
        var_z, var_wm   = self._var_ewma.update(grad_var_raw)
        in_wm = curv_wm or var_wm

        combined = max(curv_z, var_z) if self.cfg.combine == "max" else (curv_z + var_z) / 2

        self._n += 1

        alerted = False
        if not in_wm:
            if combined > self.cfg.alert_threshold:
                self._streak += 1
            else:
                self._streak = 0
            if self._streak >= self.cfg.confirm_steps:
                alerted = True
                self._streak = 0

        self._history.append(HybridState(
            step=step, curv_z=curv_z, var_z=var_z, combined_z=combined,
            in_warmup=in_wm, alerted=alerted,
        ))
        return alerted

    def compute_auroc(self, attack_start_step: int, total_steps: int) -> float:
        from sklearn.metrics import roc_auc_score
        post = [s for s in self._history if not s.in_warmup]
        if len(post) < 2:
            return float('nan')
        scores = [s.combined_z for s in post]
        labels = [1 if s.step >= attack_start_step else 0 for s in post]
        if len(set(labels)) < 2:
            return float('nan')
        try:
            return float(roc_auc_score(labels, scores))
        except Exception:
            return float('nan')

    def compute_detection_latency(self, attack_start_step: int) -> Optional[int]:
        for s in self._history:
            if s.alerted and s.step >= attack_start_step:
                return s.step - attack_start_step
        return None

    def false_positive_rate(self, attack_start_step: int) -> float:
        benign = [s for s in self._history if not s.in_warmup and s.step < attack_start_step]
        if not benign:
            return 0.0
        return sum(1 for s in benign if s.combined_z > self.cfg.alert_threshold) / len(benign)

    def get_history(self) -> List[HybridState]:
        return list(self._history)
