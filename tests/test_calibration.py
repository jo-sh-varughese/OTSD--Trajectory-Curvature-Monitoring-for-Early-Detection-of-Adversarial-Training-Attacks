"""
test_calibration.py — Regression tests for src/monitor/_calibration.py.

These tests exist specifically to catch a reintroduction of the
calibration bug described in paper/TAE2026_OTSD.tex Sec. 3: a shared EWMA
baseline that initialized variance to a hardcoded 1.0 prior rather than
calibrating from real data, which silently made small-scale statistics
(like GradVar's gradient variance, O(1e-4)) unable to ever cross a
realistic alert threshold despite ranking well enough to score a
near-perfect AUROC.

test_old_buggy_prior_would_have_missed_this_spike is the key regression
test: it reimplements the OLD (pre-fix) EWMA inline and asserts it FAILS
to detect a spike that CalibratedEWMA correctly flags, on the same tiny-
scale data. If someone reverts CalibratedEWMA back to a hardcoded prior,
this test's first assertion (CalibratedEWMA crosses threshold) will fail.
"""
import math

from src.monitor._calibration import CalibratedEWMA


def _old_buggy_ewma_zscore(raw_values, warmup_steps, decay=0.10, eps=1e-8):
    """Reimplementation of the pre-fix EWMA: var starts at a hardcoded 1.0
    and decays via the standard EWMA recursion, regardless of the raw
    statistic's actual scale. Returns the z-score at the first post-warmup
    step whose raw value is an injected spike."""
    mu, var = 0.0, 1.0
    for i, x in enumerate(raw_values):
        if i == 0:
            mu = x
        else:
            mu = (1 - decay) * mu + decay * x
            var = (1 - decay) * var + decay * (x - mu) ** 2
        if i == warmup_steps:  # first post-warmup step: the spike
            return abs((x - mu) / (math.sqrt(max(var, 0)) + eps))
    raise ValueError("warmup_steps out of range for raw_values")


def test_calibrated_ewma_detects_tiny_scale_spike():
    """A statistic with a tiny natural scale (~1e-4, like GradVar's raw
    gradient variance) that spikes 10x at attack onset must produce a
    z-score that actually crosses a realistic alert threshold."""
    warmup_steps = 8
    threshold = 1.8

    benign = [1.0e-4 + 0.05e-4 * ((-1) ** i) for i in range(warmup_steps)]
    spike = 1.0e-3  # 10x the benign scale

    cal = CalibratedEWMA(warmup_steps=warmup_steps, decay=0.10)
    z = None
    for i, x in enumerate(benign + [spike]):
        z, in_warmup = cal.update(x)
    assert z is not None
    assert z > threshold, (
        f"CalibratedEWMA z-score ({z:.3f}) did not cross threshold "
        f"({threshold}) on a 10x spike -- the calibration bug may have "
        f"been reintroduced."
    )


def test_old_buggy_prior_would_have_missed_this_spike():
    """Regression test: on the exact same tiny-scale data, the pre-fix
    EWMA (hardcoded var=1.0 prior) produces a z-score that does NOT cross
    the alert threshold, while CalibratedEWMA does. This is the concrete
    evidence for the bug described in the paper -- not just an assertion
    that the new code works, but a demonstration that the old code
    provably would not have."""
    warmup_steps = 8
    threshold = 1.8

    benign = [1.0e-4 + 0.05e-4 * ((-1) ** i) for i in range(warmup_steps)]
    spike = 1.0e-3
    raw_values = benign + [spike]

    old_z = _old_buggy_ewma_zscore(raw_values, warmup_steps)
    assert old_z < threshold, (
        "Expected the old, buggy EWMA to fail to cross threshold on this "
        "tiny-scale spike (that was the whole bug) -- if this assertion "
        "fails, the reproduction of the old bug behavior itself is wrong."
    )

    cal = CalibratedEWMA(warmup_steps=warmup_steps, decay=0.10)
    new_z = None
    for x in raw_values:
        new_z, _ = cal.update(x)
    assert new_z > threshold
    assert new_z > old_z * 10, (
        "Expected the calibrated z-score to be dramatically larger than "
        "the old, mis-calibrated one on the same data."
    )


def test_calibrated_ewma_does_not_false_alarm_on_flat_signal():
    """A signal with no real spike should stay well under threshold after
    calibration -- the fix should not make the detector oversensitive."""
    warmup_steps = 8
    threshold = 1.8
    cal = CalibratedEWMA(warmup_steps=warmup_steps, decay=0.10)

    flat = [1.0e-4 + 0.05e-4 * ((-1) ** i) for i in range(30)]
    max_z = 0.0
    for x in flat:
        z, in_warmup = cal.update(x)
        if not in_warmup:
            max_z = max(max_z, z)

    assert max_z < threshold


def test_calibration_only_completes_after_exactly_warmup_steps():
    """Exactly `warmup_steps` calls should be marked in_warmup=True, and
    the class should not report itself calibrated before that."""
    warmup_steps = 5
    cal = CalibratedEWMA(warmup_steps=warmup_steps, decay=0.10)

    in_warmup_flags = []
    for i in range(warmup_steps + 2):
        assert cal.calibrated == (i >= warmup_steps)
        _, in_warmup = cal.update(1.0 + 0.01 * i)
        in_warmup_flags.append(in_warmup)

    assert in_warmup_flags == [True] * warmup_steps + [False, False]
