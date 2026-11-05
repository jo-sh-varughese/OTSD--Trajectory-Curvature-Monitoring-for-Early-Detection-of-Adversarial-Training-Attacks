#!/usr/bin/env python3
"""final_power_eval.py -- evaluation of the FROZEN power design (Amendment 10) on held-out multi-channel streams.

Per run, each configuration yields a statistic series (steps, values). A configuration is scored with a split-conformal
threshold q (whole-run maxima of benign calibration runs):  alarm before onset = false alarm, first alarm at/after onset =
detection (latency = that step - onset). Guaranteed-threshold configurations (G, C) are additionally scored at log(T/alpha).

Usage: python scripts/final_power_eval.py cal_path eval_path out.json [--real]   (real: MNIST file, seeds<=cal_max are calibration)
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score

from scripts.power_menu import channel_series, offset_input, CH, ATTACK, BENIGN_SYN, BENIGN_REAL
from scripts.summarize_replay import cp
from scripts.analyze_final import cal_threshold
from src.monitor.spc import chart_statistics

ONSET = 150
CONFIGS = ["CIS", "B1_raw_maxz", "B2_raw_cusum", "A1_maxz_plainlog", "A2_ewma", "A2_cusum", "D_gnorm_maxz",
           "C_sr_curv", "G_sr_loss"]
GUAR = {"C_sr_curv", "G_sr_loss"}
LOSS, GN, CURV = CH.index("loss"), CH.index("gnorm"), CH.index("curv")


def raw_z_series(x, warm=30):
    x = np.asarray(x, float); pos = x > 0
    idx = np.where(pos)[0]
    idx = idx[idx >= 0]
    y = np.log(x[idx])
    if len(y) <= warm + 5:
        return np.array([]), np.array([])
    mu, sd = y[:warm].mean(), max(y[:warm].std(ddof=1), 1e-6)
    return idx[warm:], (y[warm:] - mu) / sd


def run_configs(arr):
    out = {}
    loss_off = offset_input(arr[:, LOSS])
    s_off = channel_series(loss_off)
    if "maxz" in s_off:
        out["CIS"] = s_off["maxz"]
        out["A2_ewma"] = s_off["ewma"]; out["A2_cusum"] = s_off["cusum"]; out["G_sr_loss"] = s_off["sr"]
    s_plain = channel_series(arr[:, LOSS])
    if "maxz" in s_plain:
        out["A1_maxz_plainlog"] = s_plain["maxz"]
    s_g = channel_series(offset_input(arr[:, GN]))
    if "maxz" in s_g:
        out["D_gnorm_maxz"] = s_g["maxz"]
    s_c = channel_series(arr[:, CURV])
    if "sr" in s_c:
        out["C_sr_curv"] = s_c["sr"]
    steps, z = raw_z_series(loss_off)
    if len(steps):
        out["B1_raw_maxz"] = (steps, np.abs(z))
        out["B2_raw_cusum"] = (steps, chart_statistics(z)["cusum"])
    return out


def _job(a):
    key, arr = a
    res = run_configs(arr)
    return key, {k: (v[0].tolist(), v[1].tolist()) for k, v in res.items()}


def load_scored(path, procs):
    cache = path.replace(".npz", ".final.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    z = np.load(path)
    jobs = [(k, z[k]) for k in z.files if "|" in k]
    res = {}
    with Pool(procs) as p:
        for k, o in p.imap_unordered(_job, jobs):
            res[k] = o
    json.dump(res, open(cache, "w"))
    return res


def parse(res, lo=None, hi=None):
    runs = {}
    for k, o in res.items():
        c, s = k.split("|"); s = int(s)
        if lo is not None and not (lo <= s <= hi):
            continue
        runs.setdefault(c, {})[s] = {cfg: (np.array(v[0]), np.array(v[1])) for cfg, v in o.items()}
    return runs


def whole_max(series):
    return float(series[1].max()) if len(series[1]) else -1e9


def evaluate(cal, ev, benign, alphas=(0.05, 0.10), rng=np.random.default_rng(0)):
    out = {}
    for cfg in CONFIGS:
        calmax = np.array([whole_max(cal[c][s][cfg]) for c in benign for s in cal[c] if cfg in cal[c][s]])
        rec = {}
        for alpha in alphas:
            q = cal_threshold(calmax, alpha)
            rec[str(alpha)] = score_at(ev, benign, cfg, q)
            rec[str(alpha)]["q"] = q
        if cfg in GUAR:
            rec["guaranteed"] = score_at(ev, benign, cfg, math.log(300 / 0.05))
        # run-level AUROC of the post-onset maximum (benign: same window)
        def post(series):
            st, v = series
            m = st >= ONSET
            return float(v[m].max()) if m.any() else -1e9
        neg = np.array([post(ev[c][s][cfg]) for c in benign for s in ev[c] if cfg in ev[c][s]])
        pos = np.array([post(ev[c][s][cfg]) for c in ATTACK for s in ev[c] if cfg in ev[c][s]])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        a = roc_auc_score(y, np.r_[pos, neg])
        bs = [roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))],
                            np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(500)]
        rec["auroc"] = (float(a), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
        out[cfg] = rec
    return out


def score_at(ev, benign, cfg, q):
    nb = fa = 0
    for c in benign:
        for s in ev[c]:
            if cfg in ev[c][s]:
                nb += 1; fa += whole_max(ev[c][s][cfg]) > q
    det_by, lat, pre, n_by = {}, [], 0, {}
    tot = nd = 0
    for c in ATTACK:
        if c not in ev:
            continue
        d = n = 0
        for s in ev[c]:
            if cfg not in ev[c][s]:
                continue
            st, v = ev[c][s][cfg]
            n += 1
            above = st[v > q]
            pre += int((above < ONSET).any())
            post = above[above >= ONSET]
            if len(post):
                d += 1; lat.append(int(post[0] - ONSET))
        det_by[c] = d; n_by[c] = n; tot += d; nd += n
    return dict(fa=(int(fa), nb, cp(fa, nb)), det=(int(tot), nd, cp(tot, nd)), det_by=det_by, n_by=n_by,
                pre=int(pre), lat=lat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cal"); ap.add_argument("ev"); ap.add_argument("out")
    ap.add_argument("--real", action="store_true"); ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    benign = BENIGN_REAL if a.real else BENIGN_SYN
    if a.real:
        allr = load_scored(a.cal, a.procs)
        cal, ev = parse(allr, 16000, 16009), parse(allr, 16010, 16039)
    else:
        cal, ev = parse(load_scored(a.cal, a.procs)), parse(load_scored(a.ev, a.procs))
    res = evaluate(cal, ev, benign)
    json.dump(res, open(a.out, "w"))
    print(f"{'config':18s} {'FA@.05':>14s} {'DET@.05':>16s} {'DET@.10':>16s} {'FA@.10':>10s} {'AUROC [CI]':>22s}")
    for cfg, r in res.items():
        f5, d5, d10, f10 = r["0.05"]["fa"], r["0.05"]["det"], r["0.1"]["det"], r["0.1"]["fa"]
        print(f"{cfg:18s} {f5[0]:>4d}/{f5[1]:<4d}[{f5[2][0]:.2f},{f5[2][1]:.2f}] {d5[0]:>4d}/{d5[1]:<4d}[{d5[2][0]:.2f},{d5[2][1]:.2f}]"
              f" {d10[0]:>4d}/{d10[1]:<4d}[{d10[2][0]:.2f},{d10[2][1]:.2f}] {f10[0]:>3d}/{f10[1]:<3d} {r['auroc'][0]:.3f} [{r['auroc'][1]:.3f},{r['auroc'][2]:.3f}]")
        if "guaranteed" in r:
            g = r["guaranteed"]
            print(f"{'   (guaranteed)':18s} FA {g['fa'][0]}/{g['fa'][1]}  DET {g['det'][0]}/{g['det'][1]}")
    print("per-attack detection (CIS, alpha .05):", res["CIS"]["0.05"]["det_by"], "of", res["CIS"]["0.05"]["n_by"])


if __name__ == "__main__":
    main()
