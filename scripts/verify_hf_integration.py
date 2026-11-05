#!/usr/bin/env python3
"""
verify_hf_integration.py — End-to-end smoke test of OTSDCallback against a
REAL transformers.Trainer (not a hand-rolled stub), to verify the paper's
claim in Section 5 actually holds against the installed transformers
version. Not part of the pytest suite (needs network-free local data only,
but exercises the full Trainer loop, which is slower); run manually:

    python scripts/verify_hf_integration.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import tempfile

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from transformers import Trainer, TrainingArguments
from src.integrations.hf_trainer import OTSDCallback


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 2)

    def forward(self, input_ids=None, labels=None):
        x = torch.relu(self.fc1(input_ids))
        logits = self.fc2(x)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
        return {"loss": loss, "logits": logits}


class TinyDataset(Dataset):
    def __init__(self, n=64):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, 8, generator=g)
        self.y = torch.randint(0, 2, (n,), generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"input_ids": self.x[i], "labels": self.y[i]}


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        report_path = os.path.join(tmpdir, "otsd_audit.json")
        callback = OTSDCallback(warmup_steps=2, threshold=1.8, report_path=report_path)

        args = TrainingArguments(
            output_dir=tmpdir,
            per_device_train_batch_size=8,
            num_train_epochs=2,
            logging_strategy="no",
            save_strategy="no",
            report_to=[],
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=TinyModel(),
            args=args,
            train_dataset=TinyDataset(64),
            callbacks=[callback],
        )
        trainer.train()

        assert os.path.exists(report_path), "OTSDCallback did not write a report"
        with open(report_path) as f:
            report = json.load(f)

        print("Real transformers.Trainer + OTSDCallback: SUCCESS")
        print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
        assert report["n_steps_monitored"] > 0
        assert report["verdict"] in ("pass", "flag")


if __name__ == "__main__":
    main()
