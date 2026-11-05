"""Tests for InnovationEDetector: implementation identities, synthetic-null validity,
and documentation of two known limitations (forecast bias with the linear forecaster,
no power against persistent level shifts). No ML pipeline is involved."""
import math
import numpy as np
import pytest

from src.monitor.innovation import InnovationEDetector, IEDConfig
from scripts.synthetic_null_table import streams, T, ALPHA
from scripts.replay_detectors import COMMON, FINAL, LIN

CUM_THR, SR_THR = 1 / ALPHA, T / ALPHA


def fa_rate(family, cfg_kwargs, thr, runs, seed0=50_000):
    hits = 0
    for r in range(runs):
        x = streams(family, np.random.default_rng(seed0 + r))
        d = InnovationEDetector(IEDConfig(**{**COMMON, **cfg_kwargs}))
        for i, v in enumerate(x):
            d.update(i, float(v))
        hits += d.first_crossing(thr) is not None
    return hits / runs


# ---------------------------------------------------------------- implementation identities
def test_sr_recursion_equals_sum_over_start_times():
    d = InnovationEDetector(IEDConfig(evidence="sr", bet="bounded"))
    rng = np.random.default_rng(0)
    ys = rng.uniform(0, 1, 25)
    logR = np.full(d.cfg.n_quad, -np.inf)
    for y in ys:
        logR = d._advance(logR, y)
    k = 7
    lam = d.lam[k]
    brute = sum(np.prod([1 + lam * (ys[s] - 0.5) for s in range(j, len(ys))]) for j in range(len(ys)))
    assert math.isclose(math.exp(logR[k]), brute, rel_tol=1e-9)


def test_fixed_null_uses_mirrored_bounds():
    d = InnovationEDetector(IEDConfig(null="fixed", evidence="cumulative", warmup_steps=30))
    rng = np.random.default_rng(1)
    for i, v in enumerate(np.exp(1 + rng.normal(0, 0.3, 40))):
        d.update(i, float(v))
    w = np.asarray(d._x[:30])
    assert d._mu_lo < w.mean() < d._mu0
    assert math.isclose(d._mu0 + d._mu_lo, 2 * w.mean(), rel_tol=1e-9)


# ---------------------------------------------------------------- validity (synthetic nulls)
def test_fixed_null_valid_when_stationary_but_broken_by_drift():
    cfg = dict(null="fixed", evidence="cumulative")
    assert fa_rate("gauss", cfg, CUM_THR, 120) <= 0.10          # alpha + calibration budget delta
    assert fa_rate("lin_drift", cfg, CUM_THR, 40) > 0.9         # the failure the paper documents


@pytest.mark.parametrize("family", ["gauss", "lin_drift", "quad_drift", "rand_walk", "sinus", "skewed",
                                    "smooth_lownoise"])
@pytest.mark.parametrize("evidence,thr", [("cumulative", CUM_THR), ("sr", SR_THR)])
def test_final_innovation_detector_valid_on_forecastable_nulls(family, evidence, thr):
    assert fa_rate(family, dict(null="forecast", evidence=evidence, **FINAL), thr, 80) <= 0.08


def test_sr_finite_horizon_bound():
    # P(N <= T) <= T / h for the SR e-detector, any threshold h (Markov on M_{N ^ T}).
    h = 1000.0
    rate = fa_rate("gauss", dict(null="fixed", evidence="sr"), h, 150)
    assert rate <= T / h + 0.07


# ---------------------------------------------------------------- documented limitations
def test_linear_forecaster_fails_on_smooth_nearly_noiseless_curve():
    lin = fa_rate("smooth_lownoise", dict(null="forecast", evidence="cumulative", **LIN), CUM_THR, 30)
    fin = fa_rate("smooth_lownoise", dict(null="forecast", evidence="cumulative", **FINAL), CUM_THR, 30)
    assert lin > 0.9 and fin == 0.0


def test_no_power_against_persistent_level_shift_at_guaranteed_threshold():
    # Known limitation, asserted so that it cannot be silently "fixed" by an invalid change:
    # the drift-tolerant forecaster absorbs a sustained shift and bounded bets are too slow.
    assert fa_rate("level_shift5", dict(null="forecast", evidence="sr", **FINAL), SR_THR, 40) < 0.1
