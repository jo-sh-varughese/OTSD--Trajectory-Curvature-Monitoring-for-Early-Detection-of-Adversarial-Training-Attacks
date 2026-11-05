"""Tests for the multi-channel calibrated innovation scan (scripts/power_menu.py, scripts/final_power_eval.py)."""
import math
import numpy as np

from scripts.power_menu import offset_input, lr_schedule, channel_series, CH
from scripts.final_power_eval import run_configs, score_at, whole_max
from scripts.analyze_final import cal_threshold

ONSET, S = 150, 300


def fake_run(rng, attack=False):
    loss = np.exp(rng.normal(np.log(2e-3), 0.6, S)) * np.exp(-np.arange(S) / 400.0)
    if attack:
        loss[ONSET:ONSET + 20] *= 3000.0                       # label-poisoning-like loss burst
    arr = np.ones((S, len(CH)))
    arr[:, CH.index("loss")] = loss
    for i, c in enumerate(CH):
        if c != "loss":
            arr[:, i] = np.exp(rng.normal(0.0, 0.3, S))
    return arr


def test_offset_uses_only_first_twenty_values_and_keeps_missing():
    x = np.r_[np.zeros(3), np.full(17, 2e-3), np.full(200, 5.0)]
    y = offset_input(x)
    eps = 10 * 2e-3
    assert np.allclose(y[3:], x[3:] + eps) and np.all(y[:3] == 0)
    x2 = x.copy(); x2[50:] = 1e9                               # later values must not change the offset
    assert np.allclose(offset_input(x2)[:50], y[:50])


def test_lr_schedule_matches_training_loop():
    assert np.allclose(lr_schedule("const"), 0.08)
    lr = lr_schedule("lp_cos")
    assert lr[0] < lr[9] <= 0.08 and lr[-1] < 1e-3 and lr[150] < 0.08


def test_scan_detects_loss_burst_and_is_quiet_on_benign_runs_at_conformal_threshold():
    rng = np.random.default_rng(0)
    cal = [run_configs(fake_run(rng))["CIS"] for _ in range(40)]
    q = cal_threshold(np.array([whole_max(s) for s in cal]), 0.05)
    benign = {"b": {i: {"CIS": run_configs(fake_run(rng))["CIS"]} for i in range(30)}}
    fa = score_at(benign, ["b"], "CIS", q)["fa"][0]
    assert fa <= 6                                              # ~5% of 30, generous slack
    import scripts.final_power_eval as F
    F.ATTACK = ["lp"]                                           # score_at iterates over F.ATTACK
    atk = {"lp": {i: {"CIS": run_configs(fake_run(rng, attack=True))["CIS"]} for i in range(20)}}
    r = score_at(atk, ["lp"], "CIS", q)
    assert r["det"][0] >= 18 and min(r["lat"]) >= 0
    assert r["pre"] <= 2


def test_innovation_residual_of_poisoned_loss_is_large_only_after_onset():
    rng = np.random.default_rng(1)
    steps, z = run_configs(fake_run(rng, attack=True))["CIS"]
    assert z[steps >= ONSET].max() > 20 and z[steps < ONSET].max() < 10
