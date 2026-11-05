#!/usr/bin/env python3
"""analyze_test.py -- held-out analysis: operating-point tables, run-level ROC
curves, bootstrap AUROC intervals. Writes JSON with everything the paper cites.

Usage: python scripts/analyze_test.py results/test_cnn.json results/test_tf.json paper/ieee/analysis.json
"""
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
sys.path.insert(0, ".")
from scripts.summarize_replay import summarize, load, cp, BENIGN, ATTACK

SCORED = ["adhoc", "single_K7", "fixed_cum", "fixed_sr", "forecast_cum", "forecast_sr",
          "forecast_cum_sens", "forecast_sr_sens"]
rng = np.random.default_rng(0)


def scores(runs, det):
    neg = np.array([r[det]["score"] for c in BENIGN for r in runs[c].values()])
    pos = {c: np.array([r[det]["score"] for r in runs[c].values()]) for c in ATTACK}
    return neg, pos


def pooled_auc(neg, pos):
    """AUROC attacked (all six conditions pooled) vs benign, with bootstrap CI."""
    allpos = np.concatenate(list(pos.values()))
    y = np.r_[np.ones(len(allpos)), np.zeros(len(neg))]
    s = np.r_[allpos, neg]
    a = roc_auc_score(y, s)
    bs = []
    for _ in range(1000):
        p = rng.choice(allpos, len(allpos)); n = rng.choice(neg, len(neg))
        bs.append(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]))
    return float(a), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyze(path):
    d, runs = load(path)
    _, S = summarize(path)
    out = {"summary": S, "auc": {}, "roc": {}}
    for det in SCORED:
        neg, pos = scores(runs, det)
        out["auc"][det] = pooled_auc(neg, pos)
        allpos = np.concatenate(list(pos.values()))
        y = np.r_[np.ones(len(allpos)), np.zeros(len(neg))]
        fpr, tpr, _ = roc_curve(y, np.r_[allpos, neg])
        out["roc"][det] = (fpr.tolist(), tpr.tolist())
    return out


if __name__ == "__main__":
    res = {}
    for name, path in zip(("cnn", "tf"), sys.argv[1:3]):
        res[name] = analyze(path)
    json.dump(res, open(sys.argv[3], "w"))
    for name in res:
        print(name)
        for det, (a, lo, hi) in res[name]["auc"].items():
            print(f"  {det:18s} pooled run-level AUROC {a:.3f} [{lo:.3f},{hi:.3f}]")
