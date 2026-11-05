"""
detector_grouped.py — Detector for GroupedTrajectoryMonitor.

Maintains one CalibratedEWMA per parameter-shape group ("weight",
"affine"; see trajectory_grouped.py) and fuses via max(|z_weight|,
|z_affine|), so an attack's effect on either group can cross threshold
regardless of how it compares in raw magnitude to the other group. Same
public interface as OTSDDetector for drop-in use in existing eval scripts.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional

from .trajectory import CurvatureStats
from .trajectory_grouped import GroupName
from ._calibration import CalibratedEWMA


@dataclass
class GroupedDetectorConfig:
    warmup_steps:    int   = 8
    alert_threshold: float = 1.8
    confirm_steps:   int   = 1
    ewma_decay:      float = 0.10
    eps:             float = 1e-8


@dataclass
class GroupedDetectorState:
    step:             int
    raw_scores:       Dict[GroupName, float]
    normalized_scores: Dict[GroupName, float]
    normalized_score: float   # fused = max over groups
    in_warmup:        bool
    alerted:          bool


class GroupedOTSDDetector:
    """
    Usage::

        det = GroupedOTSDDetector(GroupedDetectorConfig(warmup_steps=8, alert_threshold=1.8))
        for step in range(T):
            grouped_stats = tmon.update(step, model.parameters())
            det.update(step, grouped_stats)

        auroc = det.compute_auroc(attack_start_step=20, total_steps=T)
    """

    def __init__(self, config: GroupedDetectorConfig | None = None):
        self.cfg = config or GroupedDetectorConfig()
        self._ewmas: Dict[GroupName, CalibratedEWMA] = {
            g: CalibratedEWMA(warmup_steps=self.cfg.warmup_steps,
                               decay=self.cfg.ewma_decay, eps=self.cfg.eps)
            for g in ("weight", "affine")
        }
        self._streak = 0
        self._history: List[GroupedDetectorState] = []

    # ------------------------------------------------------------------
    def update(self, step: int, grouped_stats: Optional[Dict[GroupName, CurvatureStats]]) -> bool:
        raw_scores: Dict[GroupName, float] = {}
        norm_scores: Dict[GroupName, float] = {}
        in_wm = True

        for g, ewma in self._ewmas.items():
            stats = grouped_stats.get(g) if grouped_stats else None
            raw = stats.curvature_score if stats else 0.0
            raw_scores[g] = raw
            z, group_in_wm = ewma.update(raw)
            norm_scores[g] = z
            in_wm = in_wm and group_in_wm

        fused = max(norm_scores.values()) if norm_scores else 0.0

        alerted = False
        if not in_wm:
            if fused > self.cfg.alert_threshold:
                self._streak += 1
            else:
                self._streak = 0
            if self._streak >= self.cfg.confirm_steps:
                alerted = True
                self._streak = 0

        self._history.append(GroupedDetectorState(
            step=step, raw_scores=raw_scores, normalized_scores=norm_scores,
            normalized_score=fused, in_warmup=in_wm, alerted=alerted,
        ))
        return alerted

    # ------------------------------------------------------------------
    def compute_auroc(self, attack_start_step: int, total_steps: int) -> float:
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
        for s in self._history:
            if s.alerted and s.step >= attack_start_step:
                return s.step - attack_start_step
        return None

    def false_positive_rate(self, attack_start_step: int) -> float:
        benign = [s for s in self._history
                  if not s.in_warmup and s.step < attack_start_step]
        if not benign:
            return 0.0
        return sum(1 for s in benign if s.normalized_score > self.cfg.alert_threshold) / len(benign)

    def get_history(self) -> List[GroupedDetectorState]:
        return list(self._history)
