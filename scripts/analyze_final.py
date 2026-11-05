#!/usr/bin/env python3
"""analyze_final.py -- final evaluation per Amendment 3 of results/FROZEN_DESIGN.md.

For each architecture (cnn, tf):
  calibration = benign runs of results/final_test_<arch>.json   (whole-run max statistic)
  evaluation  = FRESH seeds results/final_fresh_<arch>.json
Outputs model-based operating points, split-conformal operating points (alpha 0.05, 0.10),
pooled run-level AUROC with bootstrap CI, ROC curves. JSON -> argv[1].
"""
import json, math, sys
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
sys.path.insert(0, ".")
from scripts.summarize_replay import load, cp, BENIGN, ATTACK

DETS = ["adhoc", "single_K7", "fixed_cum", "fixed_sr", "lin_cum", "lin_sr", "forecast_cum", "forecast_sr",
        "spc_ewma_res", "spc_cusum_res", "spc_ph_res", "spc_ewma_raw", "spc_cusum_raw", "spc_ph_raw"]
rng = np.random.default_rng(0)


def cal_threshold(vals, alpha):
    m = len(vals)
    k = math.ceil((m + 1) * (1 - alpha))
    return float("inf") if k > m else float(np.sort(vals)[k - 1])


def boot_auc(pos, neg, B=1000):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    a = roc_auc_score(y, np.r_[pos, neg])
    bs = []
    for _ in range(B):
        p = rng.choice(pos, len(pos)); n = rng.choice(neg, len(neg))
        bs.append(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]))
    return float(a), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def arch(name):
    _, cal = load(f"results/final_test_{name}.json")
    _, ev1 = load(f"results/final_fresh_{name}.json")
    _, ev2 = load(f"results/final_fresh2_{name}.json")
    ev = {c: {**ev1[c], **ev2[c]} for c in ev1}       # pooled: 15 + 15 untouched fresh seeds
    out = {}
    for det in DETS:
        rec = {}
        calmax = np.array([r[det]["maxall"] for c in BENIGN for r in cal[c].values()])
        # ---- model-based operating point (fresh seeds)
        fa = sum(r[det]["any"] for c in BENIGN for r in ev[c].values())
        nb = sum(len(ev[c]) for c in BENIGN)
        rec["model_fa"] = (int(fa), nb, cp(fa, nb))
        rec["model_fa_by_cond"] = {c: (int(sum(r[det]["any"] for r in ev[c].values())), len(ev[c])) for c in BENIGN}
        na = sum(len(ev[c]) for c in ATTACK)
        dt = sum(r[det]["post"] for c in ATTACK for r in ev[c].values())
        rec["model_det"] = (int(dt), na, cp(dt, na))
        # ---- split-conformal operating points
        for alpha in (0.05, 0.10):
            q = cal_threshold(calmax, alpha)
            fa_c = sum(r[det]["maxall"] > q for c in BENIGN for r in ev[c].values())
            det_c = {c: int(sum(r[det]["score"] > q for r in ev[c].values())) for c in ATTACK}
            tot = sum(det_c.values())
            rec[f"conf_{alpha}"] = dict(q=q, fa=(int(fa_c), nb, cp(fa_c, nb)),
                                        det=(int(tot), na, cp(tot, na)), det_by=det_c,
                                        n_by={c: len(ev[c]) for c in ATTACK})
        # ---- AUROC + ROC on fresh (post-onset window score)
        neg = np.array([r[det]["score"] for c in BENIGN for r in ev[c].values()])
        pos = np.concatenate([[r[det]["score"] for r in ev[c].values()] for c in ATTACK])
        rec["auroc"] = boot_auc(pos, neg)
        rec["auroc_by"] = {c: float(roc_auc_score(np.r_[np.ones(len(ev[c])), np.zeros(len(neg))],
                                                   np.r_[[r[det]["score"] for r in ev[c].values()], neg]))
                           for c in ATTACK}
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        f, t, _ = roc_curve(y, np.r_[pos, neg])
        rec["roc"] = (f.tolist(), t.tolist())
        out[det] = rec
    return out


if __name__ == "__main__":
    res = {n: arch(n) for n in ("cnn", "tf")}
    json.dump(res, open(sys.argv[1], "w"))
    for n in res:
        print(f"\n=== {n} (fresh seeds)")
        print(f"{'det':13s} {'model FA':>18s} {'model det':>16s} {'conf.05 FA':>18s} {'conf.05 TPR':>18s} {'conf.10 TPR':>16s} {'AUROC [CI]':>24s}")
        for d, r in res[n].items():
            f = r["model_fa"]; m = r["model_det"]; c5 = r["conf_0.05"]; c10 = r["conf_0.1"]; a = r["auroc"]
            print(f"{d:13s} {f[0]:>4d}/{f[1]:<4d}[{f[2][0]:.2f},{f[2][1]:.2f}] {m[0]:>4d}/{m[1]:<4d}[{m[2][0]:.2f},{m[2][1]:.2f}] "
                  f"{c5['fa'][0]:>4d}/{c5['fa'][1]:<4d}[{c5['fa'][2][0]:.2f},{c5['fa'][2][1]:.2f}] "
                  f"{c5['det'][0]:>4d}/{c5['det'][1]:<4d}[{c5['det'][2][0]:.2f},{c5['det'][2][1]:.2f}] "
                  f"{c10['det'][0]:>4d}/{c10['det'][1]:<4d} {a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}]")
