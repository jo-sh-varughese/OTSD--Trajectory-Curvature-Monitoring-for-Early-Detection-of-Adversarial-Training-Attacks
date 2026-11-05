#!/usr/bin/env python3
"""replay_spc.py -- SPC-chart baselines (EWMA, CUSUM, Page-Hinkley) on recorded streams, plus the
unbiasedness diagnostic of the innovation null. Results are merged into an existing replay JSON.

Residual charts use the innovation detector's own forecaster and robust scale (quadratic, floor 1.0);
raw charts standardize the log-score with its warmup mean/sd (textbook in-control estimation).
Output per run: detectors spc_<chart>_<res|raw> with the same fields as replay_detectors.py
(any/pre/post/lat/score/maxall) and, for the residual basis, zmean / zsd (diagnostic).

Usage: python scripts/replay_spc.py streams/X.npz results/final_X.json [--procs 8]
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool

from src.monitor.innovation import InnovationEDetector, IEDConfig
from src.monitor.spc import chart_statistics, raw_z, LIMITS
from scripts.replay_detectors import COMMON, FINAL


def summarize(steps, stat, limit, onset):
    steps = np.asarray(steps); stat = np.asarray(stat)
    cross = steps[stat >= limit]
    first = int(cross[0]) if len(cross) else None
    post_c = cross[cross >= onset]
    post = int(post_c[0]) if len(post_c) else None
    win = stat[steps >= onset]
    return dict(any=first is not None, pre=(first is not None and first < onset), post=post is not None,
                lat=(post - onset) if post is not None else None,
                score=float(win.max()) if len(win) else -1e9, maxall=float(stat.max()))


def run_job(job):
    key, arr, onset = job
    out = {}
    d = InnovationEDetector(IEDConfig(**{**COMMON, **FINAL, "null": "forecast", "evidence": "cumulative"}))
    for t, v in enumerate(arr):
        d.update(t, float(v))
    zs = d._zlog
    if zs:
        steps = [s for s, _ in zs]; z = np.array([v for _, v in zs])
        ch = chart_statistics(z)
        for name in ("ewma", "cusum", "ph"):
            rec = summarize(steps, ch[name], LIMITS[name], onset)
            zc = np.clip(z, -COMMON["B"], COMMON["B"])
            rec["zmean"] = float(zc.mean()); rec["zsd"] = float(z.std())
            out[f"spc_{name}_res"] = rec
    pos = np.asarray(arr) > 1e-9
    steps_all = np.arange(len(arr))[pos]
    x = np.log(np.asarray(arr)[pos])
    if len(x) > 35:
        idx, zr = raw_z(x, 30)
        ch = chart_statistics(zr)
        for name in ("ewma", "cusum", "ph"):
            out[f"spc_{name}_raw"] = summarize(steps_all[idx], ch[name], LIMITS[name], onset)
    return key, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("streams"); p.add_argument("merge_into")
    p.add_argument("--procs", type=int, default=8)
    a = p.parse_args()
    z = np.load(a.streams)
    onset = int(z["onset"])
    jobs = [(k, z[k], onset) for k in z.files if "|" in k]
    res = {}
    with Pool(a.procs) as pool:
        for key, out in pool.imap_unordered(run_job, jobs):
            res[key] = out
    base = json.load(open(a.merge_into))
    for key, out in res.items():
        base["runs"].setdefault(key, {}).update(out)
    json.dump(base, open(a.merge_into, "w"))
    print("merged", len(res), "runs into", a.merge_into)


if __name__ == "__main__":
    main()
