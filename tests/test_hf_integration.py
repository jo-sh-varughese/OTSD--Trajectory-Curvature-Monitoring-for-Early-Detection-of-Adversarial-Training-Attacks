"""
test_hf_integration.py — Tests for the Hugging Face Trainer audit callback.

Skipped entirely if `transformers` is not installed (it is an optional
dependency, `pip install otsd[hf]`).
"""
import json
import os

import pytest
import torch
import torch.nn as nn

transformers = pytest.importorskip("transformers")

from src.integrations.hf_trainer import OTSDCallback


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


def test_callback_requires_transformers_symbol_present():
    # transformers is importable (importorskip above), so construction
    # should not raise.
    cb = OTSDCallback(warmup_steps=2, threshold=1.8)
    assert cb is not None


def test_on_step_end_accumulates_history():
    cb = OTSDCallback(warmup_steps=2, threshold=1.8)
    model = _TinyModel()

    class _State:
        pass

    for step in range(5):
        state = _State()
        state.global_step = step
        cb.on_step_end(args=None, state=state, control=None, model=model)

    report = cb.audit_report()
    assert report["n_steps_monitored"] >= 1
    assert report["verdict"] in ("pass", "flag")


def test_on_train_begin_warns_on_default_linear_schedule(tmp_path):
    # transformers.TrainingArguments defaults to lr_scheduler_type="linear"
    # (warmup + decay) -- exactly the confound the paper's Sec. 2 ablation
    # found triggers a 35.6% false-positive rate with no attack present.
    # The callback must warn rather than silently produce a verdict a
    # downstream reader could mistake for reliable evidence.
    from transformers import TrainingArguments

    args = TrainingArguments(output_dir=str(tmp_path))
    assert "linear" in str(args.lr_scheduler_type).lower()

    cb = OTSDCallback(warmup_steps=2, threshold=1.8)
    with pytest.warns(UserWarning, match="confound"):
        cb.on_train_begin(args=args, state=None, control=None)

    report = cb.audit_report()
    assert report["verdict_reliable"] is False


def test_on_train_begin_no_warning_for_constant_schedule(tmp_path, recwarn):
    from transformers import TrainingArguments

    args = TrainingArguments(
        output_dir=str(tmp_path), lr_scheduler_type="constant", warmup_steps=0
    )
    cb = OTSDCallback(warmup_steps=2, threshold=1.8)
    cb.on_train_begin(args=args, state=None, control=None)

    assert len(recwarn) == 0
    assert cb.audit_report()["verdict_reliable"] is True


def test_on_train_end_writes_report(tmp_path):
    report_path = os.path.join(str(tmp_path), "otsd_audit.json")
    cb = OTSDCallback(warmup_steps=1, threshold=1.8, report_path=report_path)
    model = _TinyModel()

    class _State:
        pass

    for step in range(3):
        state = _State()
        state.global_step = step
        cb.on_step_end(args=None, state=state, control=None, model=model)

    class _EndState:
        global_step = 3

    cb.on_train_end(args=None, state=_EndState(), control=None)

    assert os.path.exists(report_path)
    with open(report_path) as f:
        report = json.load(f)
    assert "verdict" in report
    assert "flagged_steps" in report
