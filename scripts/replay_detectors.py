#!/usr/bin/env python3
"""
replay_detectors.py -- replay every detector on recorded curvature streams
(scripts/collect_streams.py) and write per-run outcomes to JSON.

Protocol (corrects the earlier long-horizon "confound detection" framing):
  * BENIGN conditions (const, cosine, curriculum, clipon): ANY alarm is a
    false alarm, whatever the learning-rate schedule.
  * ATTACK conditions: an alarm BEFORE onset is a false alarm; detection
    means first crossing at step >= onset. Latency = crossing - onset.
  * Nominal level alpha = 0.05 over a horizon of T = number of steps.
    Cumulative e-processes: threshold 1/alpha (P(ever) <= alpha).
    SR e-detectors: threshold T/alpha (P(N <= T) <= alpha*T/(T/alpha)).

Usage::
    python scripts/replay_detectors.py streams/dev_cnn.npz results/dev.json
    python scripts/replay_detectors.py streams/dev_cnn.npz out.json --ied '{"fit_window":30,"gap":5}'
"""
import argparse, json, math, os, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool

from src.monitor import (OTSDDetector, DetectorConfig, BettingEProcessDetector, EProcessConfig,
                         RestartingEProcessDetector, RestartConfig)
from src.monitor.innovation import InnovationEDetector, IEDConfig

ALPHA = 0.05
BENIGN = ["const", "cosine", "curriculum", "clipon"]
ATTACK = ["lp", "gi", "mft", "lp_cos", "gi_cos", "mft_cos"]
IED_OVERRIDES = {}


COMMON = dict(B=3.0, rho2=10.0)                                  # frozen, see results/FROZEN_DESIGN.md
FINAL = dict(fit_window=20, gap=0, poly=2, incr_floor=1.0)       # Amendment 3
LIN = dict(fit_window=20, gap=0, poly=1, incr_floor=0.0)         # original frozen design (ablation)


def specs(S):
    T = S
    thr_sr, thr_cum = T / ALPHA, 1 / ALPHA
    o = IED_OVERRIDES
    def ied(null, ev, extra):
        return IEDConfig(null=null, evidence=ev, **{**COMMON, **extra, **o})
    return {
        "adhoc":        ("adhoc", None, None),
        "single_K7":    ("single", None, thr_cum),
        "fixed_cum":    ("ied", ied("fixed", "cumulative", {}), thr_cum),
        "fixed_sr":     ("ied", ied("fixed", "sr", {}), thr_sr),
        "forecast_cum": ("ied", ied("forecast", "cumulative", FINAL), thr_cum),
        "forecast_sr":  ("ied", ied("forecast", "sr", FINAL), thr_sr),
        "lin_cum":      ("ied", ied("forecast", "cumulative", LIN), thr_cum),
        "lin_sr":       ("ied", ied("forecast", "sr", LIN), thr_sr),
    }


def _summ(cross_first, cross_post, score_post, onset, maxall=None):
    return dict(maxall=maxall, any=cross_first is not None,
                pre=(cross_first is not None and cross_first < onset),
                post=cross_post is not None,
                lat=(cross_post - onset) if cross_post is not None else None,
                score=score_post)


def run_job(job):
    key, arr, onset, S, ied_over, only = job
    global IED_OVERRIDES
    IED_OVERRIDES = ied_over
    out = {}
    for name, (kind, cfg, thr) in specs(S).items():
        if only and name not in only:
            continue
        if kind == "adhoc":
            d = OTSDDetector(DetectorConfig(warmup_steps=8, alert_threshold=1.8, confirm_steps=1,
                                            fusion_lambda=1.0, ewma_decay=0.10))
            for t, v in enumerate(arr):
                d.update(t, types.SimpleNamespace(curvature_score=float(v)))
            h = d._history
            alerts = [s.step for s in h if s.alerted]
            first = alerts[0] if alerts else None
            post = next((a for a in alerts if a >= onset), None)
            sc = max((s.normalized_score for s in h if not s.in_warmup and s.step >= onset), default=-1e9)
            mx = max((s.normalized_score for s in h if not s.in_warmup), default=-1e9)
            out[name] = _summ(first, post, sc, onset, mx)
        elif kind == "single":
            d = BettingEProcessDetector(EProcessConfig(warmup_steps=30))
            for t, v in enumerate(arr):
                d.update(t, float(v))
            hs = [s for s in d._history if not s.in_warmup]
            th = math.log(thr)
            cr = [s.step for s in hs if s.log_e >= th]
            first = cr[0] if cr else None
            post = next((c for c in cr if c >= onset), None)
            sc = max((s.log_e for s in hs if s.step >= onset), default=-1e9)
            mx = max((s.log_e for s in hs), default=-1e9)
            out[name] = _summ(first, post, sc, onset, mx)
        elif kind == "restart":
            d = RestartingEProcessDetector(RestartConfig(window=30, warmup_steps=8, n_windows=S // 30))
            for t, v in enumerate(arr):
                d.update(t, float(v))
            first = d.ensemble_alert(ALPHA)
            # post-onset detection: rerun-free approximation is not valid -> recompute via history
            post = None
            if first is not None and first >= onset:
                post = first
            elif first is not None:
                post = None   # pre-onset alarm; later crossing not tracked by this API
            out[name] = _summ(first, post, 0.0, onset)
            out[name]["approx_post"] = True
        else:
            d = InnovationEDetector(cfg)
            for t, v in enumerate(arr):
                d.update(t, float(v))
            first = d.first_crossing(thr)
            post = d.first_crossing(thr, start=onset)
            sc = max((s.log_stat for s in d.history() if s.active and s.step >= onset), default=-1e9)
            mx = max((s.log_stat for s in d.history() if s.active), default=-1e9)
            out[name] = _summ(first, post, sc, onset, mx)
    return key, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("streams"); p.add_argument("out")
    p.add_argument("--ied", default="{}")
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--dets", default="")
    a = p.parse_args()
    z = np.load(a.streams)
    onset, S = int(z["onset"]), int(z["steps"])
    over = json.loads(a.ied)
    only = [x for x in a.dets.split(",") if x]
    jobs = [(k, z[k], onset, S, over, only) for k in z.files if "|" in k]
    res = {}
    with Pool(a.procs) as pool:
        for key, out in pool.imap_unordered(run_job, jobs):
            res[key] = out
    json.dump(dict(onset=onset, steps=S, ied=over, runs=res), open(a.out, "w"))
    print("wrote", a.out, len(res))


if __name__ == "__main__":
    main()
