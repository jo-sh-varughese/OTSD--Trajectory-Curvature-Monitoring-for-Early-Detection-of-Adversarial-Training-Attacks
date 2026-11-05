#!/usr/bin/env python3
"""analyze_extra.py -- (1) unbiasedness diagnostic of the innovation null, (2) seed-level conformal calibration.

(1) For every benign run we take the mean of the clipped standardized residual (zmean). Under the innovation null it
    is ~0; we report the mean, sd and the share of runs with |zmean| above 0.25 and 0.5, per data set.
(2) The four benign runs of one seed share data and initialization. Seed-level calibration uses one statistic per seed
    (the maximum over that seed's benign runs); calibration and evaluation seeds are disjoint.
Usage: python scripts/analyze_extra.py results/analysis_extra.json
"""
import json, math, sys
import numpy as np
sys.path.insert(0, ".")
from scripts.summarize_replay import load, cp, BENIGN, ATTACK
from scripts.analyze_final import cal_threshold

REAL_BEN = ["const", "cosine", "clipon"]


def merged(paths):
    out = {}
    for p in paths:
        _, r = load(p)
        for c in r:
            out.setdefault(c, {}).update(r[c])
    return out


def zmeans(runs, benign, seeds=None):
    v = [r["spc_ewma_res"]["zmean"] for c in benign for s, r in runs[c].items()
         if "spc_ewma_res" in r and (seeds is None or seeds(s))]
    return np.array(v)


def unbiasedness():
    sets = {"CNN": (merged(["results/final_fresh_cnn.json", "results/final_fresh2_cnn.json"]), BENIGN, None),
            "Transformer": (merged(["results/final_fresh_tf.json", "results/final_fresh2_tf.json"]), BENIGN, None),
            "MNIST": (merged(["results/final_real_mnist.json", "results/final_real_mnist2.json"]), REAL_BEN, lambda s: s >= 6010),
            "CIFAR-10": (merged(["results/final_real_cifar.json"]), REAL_BEN, None)}
    res = {}
    for name, (runs, ben, sel) in sets.items():
        z = zmeans(runs, ben, sel)
        res[name] = dict(n=int(len(z)), mean=float(z.mean()), sd=float(z.std()),
                         frac025=float(np.mean(np.abs(z) > 0.25)), frac05=float(np.mean(np.abs(z) > 0.5)),
                         min=float(z.min()), max=float(z.max()))
    return res


def seed_level(arch, dets=("forecast_cum", "forecast_sr", "adhoc")):
    cal = merged([f"results/final_test_{arch}.json"])
    ev = merged([f"results/final_fresh_{arch}.json", f"results/final_fresh2_{arch}.json"])
    cal_seeds = sorted({s for c in BENIGN for s in cal[c]})
    ev_seeds = sorted({s for c in BENIGN for s in ev[c]})
    out = {}
    for det in dets:
        cal_stat = np.array([max(cal[c][s][det]["maxall"] for c in BENIGN) for s in cal_seeds])
        ev_stat = {s: max(ev[c][s][det]["maxall"] for c in BENIGN) for s in ev_seeds}
        rec = {}
        for alpha in (0.05, 0.10):
            q = cal_threshold(cal_stat, alpha)
            fa = sum(v > q for v in ev_stat.values())
            dets_ = sum(ev[c][s][det]["score"] > q for c in ATTACK for s in ev[c])
            nd = sum(len(ev[c]) for c in ATTACK)
            rec[str(alpha)] = dict(q=q, seed_fa=(int(fa), len(ev_seeds), cp(fa, len(ev_seeds))),
                                   det=(int(dets_), nd, cp(dets_, nd)), m_cal=len(cal_seeds))
        out[det] = rec
    return out


if __name__ == "__main__":
    res = {"unbiasedness": unbiasedness(), "seed_level": {a: seed_level(a) for a in ("cnn", "tf")}}
    json.dump(res, open(sys.argv[1], "w"))
    print("UNBIASEDNESS (mean clipped standardized residual per benign run)")
    for k, v in res["unbiasedness"].items():
        print(f"  {k:12s} n={v['n']:3d} mean={v['mean']:+.3f} sd={v['sd']:.3f} range=[{v['min']:+.2f},{v['max']:+.2f}]"
              f"  |zmean|>0.25: {100*v['frac025']:.0f}%  >0.5: {100*v['frac05']:.0f}%")
    print("SEED-LEVEL CONFORMAL (disjoint calibration seeds; one statistic per seed)")
    for arch, d in res["seed_level"].items():
        for det, r in d.items():
            for al, x in r.items():
                print(f"  {arch} {det:13s} alpha={al}: m_cal={x['m_cal']} q={x['q']:.2f} seed-FA {x['seed_fa'][0]}/{x['seed_fa'][1]}"
                      f" [{x['seed_fa'][2][0]:.2f},{x['seed_fa'][2][1]:.2f}]  detections {x['det'][0]}/{x['det'][1]}")
