#!/usr/bin/env python3
"""analyze_real.py -- real-data evaluation (Amendment 4): benign = const, cosine, clipon.

MNIST: seeds 6000-6009 = conformal calibration, 6010-6019 = evaluation.
CIFAR-10/ResNet-18: all seeds evaluated with model-based thresholds only.
Usage: python scripts/analyze_real.py mnist results/final_real_mnist.json out.json
       python scripts/analyze_real.py cifar results/final_real_cifar.json out.json
"""
import json, math, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, ".")
from scripts.summarize_replay import load, cp
from scripts.analyze_final import cal_threshold, boot_auc

BEN = ["const", "cosine", "clipon"]
ATK = ["lp", "gi", "mft", "lp_cos", "gi_cos", "mft_cos"]
DETS = ["adhoc", "single_K7", "fixed_cum", "fixed_sr", "lin_cum", "lin_sr", "forecast_cum", "forecast_sr",
        "spc_ewma_res", "spc_cusum_res", "spc_ph_res", "spc_ewma_raw", "spc_cusum_raw", "spc_ph_raw"]


def split(runs, lo, hi):
    return {c: {s: r for s, r in runs[c].items() if lo <= s <= hi} for c in runs}


def main(kind, path, out):
    _, runs = load(path)
    if kind == "mnist":
        import os
        extra = path.replace("final_real_mnist.json", "final_real_mnist2.json")
        if os.path.exists(extra):                       # Amendment 7: seeds 6020-6039
            _, r2 = load(extra)
            runs = {c: {**runs[c], **r2.get(c, {})} for c in runs}
        cal, ev = split(runs, 6000, 6009), split(runs, 6010, 6039)
    else:
        cal, ev = None, runs
    res = {}
    for det in DETS:
        rec = {}
        nb = sum(len(ev[c]) for c in BEN); na = sum(len(ev[c]) for c in ATK)
        fa = sum(r[det]["any"] for c in BEN for r in ev[c].values())
        dt = sum(r[det]["post"] for c in ATK for r in ev[c].values())
        rec["model_fa"] = (int(fa), nb, cp(fa, nb)); rec["model_det"] = (int(dt), na, cp(dt, na))
        rec["fa_by"] = {c: (int(sum(r[det]["any"] for r in ev[c].values())), len(ev[c])) for c in BEN}
        neg = np.array([r[det]["score"] for c in BEN for r in ev[c].values()])
        pos = np.concatenate([[r[det]["score"] for r in ev[c].values()] for c in ATK])
        rec["auroc"] = boot_auc(pos, neg)
        if cal is not None:
            calmax = np.array([r[det]["maxall"] for c in BEN for r in cal[c].values()])
            for alpha in (0.05, 0.10):
                q = cal_threshold(calmax, alpha)
                fa_c = sum(r[det]["maxall"] > q for c in BEN for r in ev[c].values())
                d_c = sum(r[det]["score"] > q for c in ATK for r in ev[c].values())
                rec[f"conf_{alpha}"] = dict(q=q, fa=(int(fa_c), nb, cp(fa_c, nb)), det=(int(d_c), na, cp(d_c, na)))
        res[det] = rec
    json.dump(res, open(out, "w"))
    print(f"{kind}: benign runs={nb}, attacked runs={na}")
    for d, r in res.items():
        s = f"{d:13s} FA {r['model_fa'][0]:>3d}/{r['model_fa'][1]:<3d} det {r['model_det'][0]:>3d}/{r['model_det'][1]:<3d} AUROC {r['auroc'][0]:.3f} [{r['auroc'][1]:.3f},{r['auroc'][2]:.3f}]"
        if "conf_0.05" in r:
            c = r["conf_0.05"]; s += f" | conf.05 FA {c['fa'][0]}/{c['fa'][1]} TPR {c['det'][0]}/{c['det'][1]}"
        print(s)


if __name__ == "__main__":
    main(*sys.argv[1:4])
