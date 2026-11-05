#!/usr/bin/env python3
"""power_menu.py -- multi-channel innovation statistics and the fixed menu of Amendments 9 / 9b.

Per run (array S x 6: curv, loss, gnorm, vnorm, smooth, div) and per channel an InnovationEDetector
(forecast null, quadratic forecaster, floor 1.0, SR evidence) supplies the unclipped standardized residual z_t and the
bounded-SR log-evidence. Channel inputs:
    plain   : log(x)                        (the detector's own transform)
    +off    : log(x + eps), eps = 10 * median of the first 20 positive values of x (predictable from step 20)
    vnorm_lr: log(vnorm / lr_t), lr_t the known learning-rate schedule of the run's condition
Menu statistics per channel: ewma, cusum (SPC charts on z), sr (log-evidence), maxz (|z|). Fusions over the six
plain channels (ALL_sum, ALL_max) and over the six +off channels (ALLoff_sum, ALLoff_max), aligned on common steps.
Each statistic gives (post-onset maximum, whole-run maximum) per run.

CLI (dev selection):  python scripts/power_menu.py dev streams_m/dev_cnn.npz streams_m/dev_tf.npz results/power_menu_dev2.json
Library:              compute_scores(arr, onset, cond) -> {name: (post_max, all_max)}
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score

from src.monitor.innovation import InnovationEDetector, IEDConfig
from src.monitor.spc import chart_statistics
from scripts.replay_detectors import COMMON, FINAL

CH = ["curv", "loss", "gnorm", "vnorm", "smooth", "div"]
STATS = ["ewma", "cusum", "sr", "maxz"]
BENIGN_SYN = ["const", "cosine", "curriculum", "clipon"]
BENIGN_REAL = ["const", "cosine", "clipon"]
ATTACK = ["lp", "gi", "mft", "lp_cos", "gi_cos", "mft_cos"]
COSINE = {"cosine", "lp_cos", "gi_cos", "mft_cos"}
BASE_LR, S_STEPS = 0.08, 300


def lr_schedule(cond, S=S_STEPS, base=BASE_LR):
    t = np.arange(S, dtype=float)
    if cond not in COSINE:
        return np.full(S, base)
    w = 10
    lr = np.where(t < w, base * (t + 1) / w, base * 0.5 * (1 + np.cos(np.pi * (t - w) / max(1, S - w))))
    return lr


def offset_input(x, n=20):
    x = np.asarray(x, float)
    pos = x[:n][x[:n] > 0]
    eps = 10.0 * float(np.median(pos)) if len(pos) else 1e-6
    return np.where(x > 0, x + eps, 0.0)


def channel_series(x):
    """dict stat -> (steps, values) for one channel stream x (length S, >0 when present)."""
    d = InnovationEDetector(IEDConfig(**{**COMMON, **FINAL, "null": "forecast", "evidence": "sr"}))
    for t, v in enumerate(x):
        d.update(t, float(v))
    if not d._zlog:
        return {}
    steps = np.array([s for s, _ in d._zlog]); z = np.array([v for _, v in d._zlog])
    ch = chart_statistics(z)
    sr = {s.step: s.log_stat for s in d._hist if s.active}
    return {"ewma": (steps, ch["ewma"]), "cusum": (steps, ch["cusum"]),
            "sr": (steps, np.array([sr[s] for s in steps])), "maxz": (steps, np.abs(z))}


def _summ(steps, v, onset):
    m = steps >= onset
    return (float(v[m].max()) if m.any() else -1e9, float(v.max()))


def _fuse(per, names, st, tag, onset, out):
    avail = [c for c in names if st in per[c]]
    if not avail:
        return
    common = None
    for c in avail:
        s = set(per[c][st][0].tolist()); common = s if common is None else common & s
    if not common:
        return
    cs = np.array(sorted(common))
    lookup = {c: dict(zip(per[c][st][0].tolist(), per[c][st][1])) for c in avail}
    mat = np.vstack([np.array([lookup[c][s] for s in cs]) for c in avail])
    for agg, f in (("sum", mat.sum(0)), ("max", mat.max(0))):
        out[f"{st}:{tag}_{agg}"] = _summ(cs, f, onset)


def compute_scores(arr, onset, cond="const"):
    arr = np.asarray(arr)
    per = {}
    for i, c in enumerate(CH):
        per[c] = channel_series(arr[:, i])
        per[c + "+off"] = channel_series(offset_input(arr[:, i]))
    lr = lr_schedule(cond, arr.shape[0])
    v = arr[:, CH.index("vnorm")]
    per["vnorm_lr"] = channel_series(np.where(v > 0, v / lr, 0.0))
    out = {}
    for name, series in per.items():
        for st, (steps, vals) in series.items():
            out[f"{st}:{name}"] = _summ(steps, vals, onset)
    for st in STATS:
        _fuse(per, CH, st, "ALL", onset, out)
        _fuse(per, [c + "+off" for c in CH], st, "ALLoff", onset, out)
    return out


def _job(a):
    key, arr, onset = a
    return key, compute_scores(arr, onset, key.split("|")[0])


def score_file(path, procs=10):
    cache = path.replace(".npz", ".v2.scores.json")
    if os.path.exists(cache):
        return {k: {n: tuple(v) for n, v in o.items()} for k, o in json.load(open(cache)).items()}
    z = np.load(path)
    onset = int(z["onset"])
    jobs = [(k, z[k], onset) for k in z.files if "|" in k]
    res = {}
    with Pool(procs) as p:
        for k, o in p.imap_unordered(_job, jobs):
            res[k] = o
    json.dump(res, open(cache, "w"))
    return res


def split(res):
    out = {}
    for k, o in res.items():
        c, s = k.split("|")
        out.setdefault(c, {})[int(s)] = o
    return out


def pooled_auroc(runs, name, benign):
    neg = [runs[c][s][name][0] for c in benign for s in runs[c] if name in runs[c][s]]
    pos = [runs[c][s][name][0] for c in ATTACK for s in runs[c] if name in runs[c][s]]
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg))


def tpr_at_fpr(runs, name, benign, fpr=0.05):
    neg = np.array([runs[c][s][name][1] for c in benign for s in runs[c] if name in runs[c][s]])
    pos = np.array([runs[c][s][name][0] for c in ATTACK for s in runs[c] if name in runs[c][s]])
    return float((pos > np.quantile(neg, 1 - fpr)).mean())


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        cnn = split(score_file(sys.argv[2])); tf = split(score_file(sys.argv[3]))
        names = sorted(set.intersection(*[set(next(iter(r.values()))[s].keys()) if False else set(list(list(r.values())[0].values())[0].keys())
                                          for r in (cnn, tf)]))
        rows = []
        for n in names:
            a1 = pooled_auroc(cnn, n, BENIGN_SYN); a2 = pooled_auroc(tf, n, BENIGN_SYN)
            rows.append(dict(name=n, cnn=a1, tf=a2, mean=(a1 + a2) / 2,
                             tpr_cnn=tpr_at_fpr(cnn, n, BENIGN_SYN), tpr_tf=tpr_at_fpr(tf, n, BENIGN_SYN)))
        rows.sort(key=lambda r: -r["mean"])
        json.dump(rows, open(sys.argv[4], "w"))
        print(f"{len(rows)} candidates\n{'statistic':18s} {'AUROC cnn':>10s} {'AUROC tf':>9s} {'mean':>6s} {'TPR@5% cnn':>11s} {'TPR@5% tf':>10s}")
        for r in rows[:18]:
            print(f"{r['name']:18s} {r['cnn']:10.3f} {r['tf']:9.3f} {r['mean']:6.3f} {r['tpr_cnn']:11.2f} {r['tpr_tf']:10.2f}")
