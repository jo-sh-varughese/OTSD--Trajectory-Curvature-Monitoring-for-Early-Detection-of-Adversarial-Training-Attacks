#!/usr/bin/env python3
"""synthetic_null_table.py -- empirical false-alarm rate of each detector on synthetic
log-score streams (no ML pipeline). Streams are built in LOG space and exponentiated,
because the detectors log-transform their input.

Null-consistent (forecastable) families: gauss, lin_drift, quad_drift, rand_walk, sinus,
skewed, heavy_t3, smooth_lownoise (nearly noise-free curve with sign-changing acceleration).
Null-violating controls: level_shift (benign-looking +3 sigma jump at t=150), which an honest
innovation detector MAY reject; we report it as power, not as a false alarm.

Usage: python scripts/synthetic_null_table.py out.json [--runs 200]
"""
import argparse, json, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, ".")
from src.monitor.innovation import InnovationEDetector, IEDConfig
from scripts.replay_detectors import COMMON, FINAL, LIN
from scripts.summarize_replay import cp

T, SIG, ALPHA = 300, 0.3, 0.05
t = np.arange(T)


def streams(name, rng):
    n = rng.normal(0, SIG, T)
    if name == "gauss":            x = 1.0 + n
    elif name == "lin_drift":      x = 1.0 + 0.02 * SIG * t + n                       # 6 sigma total
    elif name == "quad_drift":     x = 1.0 + 8 * SIG * (t / T) ** 2 + n               # accelerating, 8 sigma total
    elif name == "rand_walk":      x = 1.0 + np.cumsum(rng.normal(0, 0.02, T)) + n
    elif name == "sinus":          x = 1.0 + 0.8 * np.sin(np.pi * t / T) + rng.normal(0, 0.2, T)
    elif name == "skewed":         x = 0.5 + rng.gamma(4.0, 0.15, T)
    elif name == "heavy_t3":       x = 1.0 + SIG * rng.standard_t(3, T) / np.sqrt(3)
    elif name == "smooth_lownoise": x = 1.5 * np.sin(2 * np.pi * t / 200 + rng.uniform(0, 0.3)) + rng.normal(0, 0.02, T)
    elif name == "level_shift":    x = 1.0 + n + np.where(t >= 150, 3 * SIG, 0.0)    # 3-sigma persistent shift
    elif name == "level_shift5":   x = 1.0 + n + np.where(t >= 150, 5 * SIG, 0.0)
    else: raise ValueError(name)
    return np.exp(x)


FAMS = ["gauss", "lin_drift", "quad_drift", "rand_walk", "sinus", "skewed", "heavy_t3", "smooth_lownoise",
        "level_shift", "level_shift5"]
DETS = {
    "fixed_cum":    (dict(null="fixed", evidence="cumulative"), 1 / ALPHA),
    "fixed_sr":     (dict(null="fixed", evidence="sr"), T / ALPHA),
    "lin_cum":      (dict(null="forecast", evidence="cumulative", **LIN), 1 / ALPHA),
    "lin_sr":       (dict(null="forecast", evidence="sr", **LIN), T / ALPHA),
    "forecast_cum": (dict(null="forecast", evidence="cumulative", **FINAL), 1 / ALPHA),
    "forecast_sr":  (dict(null="forecast", evidence="sr", **FINAL), T / ALPHA),
}


def job(a):
    fam, seed = a
    rng = np.random.default_rng(seed)
    x = streams(fam, rng)
    out = {}
    for k, (kw, thr) in DETS.items():
        d = InnovationEDetector(IEDConfig(**{**COMMON, **kw}))
        for i, v in enumerate(x):
            d.update(i, float(v))
        out[k] = d.first_crossing(thr) is not None
    return fam, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--runs", type=int, default=200)
    a = ap.parse_args()
    jobs = [(f, 10_000 + r) for f in FAMS for r in range(a.runs)]
    res = {f: {k: 0 for k in DETS} for f in FAMS}
    with Pool(14) as p:
        for fam, out in p.imap_unordered(job, jobs, chunksize=4):
            for k, v in out.items():
                res[fam][k] += int(v)
    json.dump(dict(runs=a.runs, res=res), open(a.out, "w"))
    print(f"{'family':16s}" + "".join(f"{k:>14s}" for k in DETS))
    for f in FAMS:
        print(f"{f:16s}" + "".join(f"{res[f][k]/a.runs:>14.3f}" for k in DETS))
