"""
hf_trainer.py — Hugging Face `transformers.Trainer` callback that attaches
OTSD as a training-integrity audit hook.

Motivation (Trust-AI-Eval workshop framing): a benchmark or leaderboard score
for a fine-tuned model is only as trustworthy as the training run that
produced the checkpoint. Leaderboard submitters currently disclose nothing
about *how* a submitted checkpoint was trained. This callback lets a trainer
(or a third-party auditor re-running the job) attach a black-box, no-reference
audit trace to a HF training run and emit a machine-readable integrity report
alongside the checkpoint — evidence that can be attached to a model card or
leaderboard submission.

This is intentionally a thin adapter: all detection logic stays in
`otsd.monitor`. Import is lazy so `transformers` is not a hard dependency.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict
from typing import Optional

from ..monitor import OTSDDetector, DetectorConfig, TrajectoryMonitor, TrajectoryMonitorConfig

# `transformers` stays an optional dependency: this module must remain
# importable without it (so e.g. `from otsd.integrations.hf_trainer import
# OTSDCallback` doesn't blow up a package that never touches HF). If it IS
# installed, OTSDCallback subclasses the real TrainerCallback so it inherits
# no-op defaults for every lifecycle event (on_init_end, on_epoch_begin,
# on_log, ...) the CallbackHandler dispatches via getattr -- without this,
# Trainer.__init__ crashes on the very first non-on_step_end/on_train_end
# event with AttributeError. Verified against a real transformers.Trainer
# run, not just isolated unit calls -- see scripts/verify_hf_integration.py.
try:
    from transformers import TrainerCallback as _TrainerCallback
    _HAS_TRANSFORMERS = True
except ImportError:
    _TrainerCallback = object
    _HAS_TRANSFORMERS = False


class OTSDCallback(_TrainerCallback):
    """
    Usage::

        from transformers import Trainer
        from otsd.integrations.hf_trainer import OTSDCallback

        cb = OTSDCallback(warmup_steps=8, threshold=1.8, report_path="otsd_audit.json")
        trainer = Trainer(..., callbacks=[cb])
        trainer.train()
        # cb.audit_report() -> dict with alert steps, scores, and a
        # pass/flag verdict suitable for attaching to a model card.
    """

    def __init__(
        self,
        warmup_steps: int = 8,
        threshold: float = 1.8,
        report_path: Optional[str] = None,
    ):
        if not _HAS_TRANSFORMERS:
            raise ImportError(
                "OTSDCallback requires `transformers`. Install with "
                "`pip install otsd[hf]` or `pip install transformers`."
            )

        self._monitor = TrajectoryMonitor(TrajectoryMonitorConfig())
        self._detector = OTSDDetector(DetectorConfig(warmup_steps=warmup_steps, alert_threshold=threshold))
        self._report_path = report_path
        self._flags = []
        self._schedule_warned = False

    # transformers.TrainerCallback protocol -------------------------------
    def on_train_begin(self, args, state, control, **kwargs):
        # The paper's own confound ablation (Sec. 2) found LR warmup+decay
        # produces a 35.6% false-positive rate with no attack present --
        # and transformers.TrainingArguments defaults to
        # lr_scheduler_type="linear" (warmup + linear decay), i.e. most
        # real Trainer runs are already in the confound regime by default.
        # Warn loudly rather than let a user trust a flag/pass verdict this
        # detector cannot currently distinguish from routine scheduling.
        scheduler_type = str(getattr(args, "lr_scheduler_type", "")).lower()
        is_constant = "constant" in scheduler_type
        has_warmup = getattr(args, "warmup_steps", 0) or getattr(args, "warmup_ratio", 0)
        if not is_constant or has_warmup:
            warnings.warn(
                "OTSDCallback: this run uses lr_scheduler_type="
                f"'{getattr(args, 'lr_scheduler_type', '?')}' "
                f"(warmup_steps={getattr(args, 'warmup_steps', '?')}). "
                "The underlying detector's own confound ablation found LR "
                "warmup/decay schedules trigger false integrity alerts at "
                "~35.6% FPR with no attack present. A 'flag' verdict from "
                "this callback under a non-constant schedule is NOT "
                "reliable evidence of tampering -- treat any verdict here "
                "as informative only under a constant learning rate, and "
                "as inconclusive otherwise. See paper Sec. 2 and Sec. 6.",
                stacklevel=2,
            )
            self._schedule_warned = True
        return control

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None:
            return control
        curv = self._monitor.update(state.global_step, list(model.parameters()))
        alerted = self._detector.update(state.global_step, curv)
        if alerted:
            self._flags.append(state.global_step)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if self._report_path:
            with open(self._report_path, "w") as f:
                json.dump(self.audit_report(), f, indent=2)
        return control

    # ----------------------------------------------------------------
    def audit_report(self) -> dict:
        """Machine-readable audit trace for a model card / leaderboard submission."""
        history = [asdict(s) for s in self._detector.get_history()]
        return {
            "otsd_version": "0.1.0",
            "flagged_steps": list(self._flags),
            "verdict": "flag" if self._flags else "pass",
            "verdict_reliable": not self._schedule_warned,
            "n_steps_monitored": len(history),
            "history": history,
        }
