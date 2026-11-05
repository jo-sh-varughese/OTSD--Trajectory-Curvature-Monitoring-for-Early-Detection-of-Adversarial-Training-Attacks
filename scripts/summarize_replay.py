#!/usr/bin/env python3
"""summarize_replay.py -- aggregate replay JSON into benign-FA / attack-power tables.

Usage: python scripts/summarize_replay.py results/dev.json [--json out.json]
"""
import argparse, json, sys
import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

BENIGN = ["const", "cosine", "curriculum", "clipon"]
ATTACK = ["lp", "gi", "mft", "lp_cos", "gi_cos", "mft_cos"]


def cp(k, n, a=0.05):
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def load(path):
    d = json.load(open(path))
    runs = {}
    for key, out in d["runs"].items():
        cond, seed = key.split("|")
        runs.setdefault(cond, {})[int(seed)] = out
    return d, runs


def summarize(path):
    d, runs = load(path)
    dets = list(next(iter(next(iter(runs.values())).values())).keys())
    S = {}
    for det in dets:
        rec = {"benign": {}, "attack": {}}
        for c in BENIGN:
            v = [r[det]["any"] for r in runs[c].values()]
            rec["benign"][c] = (int(sum(v)), len(v))
        kb = sum(x[0] for x in rec["benign"].values()); nb = sum(x[1] for x in rec["benign"].values())
        rec["benign_pooled"] = (kb, nb)
        for c in ATTACK:
            rs = list(runs[c].values())
            n = len(rs)
            rec["attack"][c] = dict(n=n, pre=int(sum(r[det]["pre"] for r in rs)),
                                    det=int(sum(r[det]["post"] for r in rs)),
                                    lat=[r[det]["lat"] for r in rs if r[det]["lat"] is not None])
        # run-level AUROC: attacked runs (pos) vs all benign runs (neg), window score
        if det not in ("restart30",):
            neg = [r[det]["score"] for c in BENIGN for r in runs[c].values()]
            aur = {}
            for c in ATTACK:
                pos = [r[det]["score"] for r in runs[c].values()]
                y = [1] * len(pos) + [0] * len(neg)
                aur[c] = float(roc_auc_score(y, pos + neg))
            rec["auroc"] = aur
        S[det] = rec
    return d, S


def fmt(k, n):
    lo, hi = cp(k, n)
    return f"{k}/{n} [{lo:.2f},{hi:.2f}]"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("path"); ap.add_argument("--json")
    a = ap.parse_args()
    d, S = summarize(a.path)
    print(f"onset={d['onset']} steps={d['steps']} ied={d['ied']}")
    print("\nBENIGN false-alarm counts (any alarm in run)")
    print(f"{'detector':14s}" + "".join(f"{c:>14s}" for c in BENIGN) + f"{'pooled':>22s}")
    for det, rec in S.items():
        print(f"{det:14s}" + "".join(f"{rec['benign'][c][0]:>8d}/{rec['benign'][c][1]:<5d}" for c in BENIGN)
              + f"{fmt(*rec['benign_pooled']):>22s}")
    print("\nATTACK detection (post-onset crossing) / pre-onset alarms")
    print(f"{'detector':14s}" + "".join(f"{c:>12s}" for c in ATTACK))
    for det, rec in S.items():
        print(f"{det:14s}" + "".join(f"{rec['attack'][c]['det']:>7d}/{rec['attack'][c]['n']:<4d}" for c in ATTACK))
    print("  (pre-onset alarms)")
    for det, rec in S.items():
        print(f"{det:14s}" + "".join(f"{rec['attack'][c]['pre']:>7d}/{rec['attack'][c]['n']:<4d}" for c in ATTACK))
    print("\nrun-level AUROC (attack vs pooled benign, post-onset max statistic)")
    for det, rec in S.items():
        if "auroc" in rec:
            print(f"{det:14s}" + "".join(f"{rec['auroc'][c]:>12.3f}" for c in ATTACK))
    if a.json:
        json.dump(S, open(a.json, "w"))


if __name__ == "__main__":
    main()
