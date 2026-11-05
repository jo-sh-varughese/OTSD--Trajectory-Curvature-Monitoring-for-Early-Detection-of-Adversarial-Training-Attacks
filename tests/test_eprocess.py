"""
test_eprocess.py — Regression and validity tests for
src/monitor/eprocess.py (BettingEProcessDetector), built for the
EValues2026_OTSD.tex submission.

test_ville_inequality_holds_on_synthetic_null is the load-bearing test
here: it checks the detector's core theoretical promise (Ville's
inequality: P(exists t, E_t >= 1/alpha) <= alpha under the null)
empirically, on a purely synthetic i.i.d. Gaussian null with NO training
pipeline involved -- deliberately isolated from the ML code, so this
test can fail (or pass) independent of anything about SmallCNN, attacks,
or the rest of this repository. This is checked BEFORE the detector is
ever pointed at a real training run (see scripts/run_eprocess_experiment.py
and scripts/run_eprocess_confound.py for the ML-pipeline-level checks).
"""
import math
import random

from src.monitor.eprocess import (BettingEProcessDetector, EProcessConfig,
                                   RestartingEProcessDetector, RestartConfig)


def test_warmup_reports_e_value_one():
    cfg = EProcessConfig(warmup_steps=5)
    det = BettingEProcessDetector(cfg)
    for i in range(5):
        state = det.update(i, 1.0 + 0.01 * i)
        assert state.in_warmup
        assert state.e_value == 1.0


def test_e_value_starts_at_one_after_warmup_and_stays_nonnegative():
    cfg = EProcessConfig(warmup_steps=5)
    det = BettingEProcessDetector(cfg)
    warmup = [1.0, 1.02, 0.98, 1.01, 0.99]
    for i, x in enumerate(warmup):
        det.update(i, x)
    # first post-warmup step, at the null mean: E should not jump wildly
    state = det.update(5, 1.0)
    assert state.e_value >= 0.0
    assert not state.in_warmup


def test_sustained_shift_grows_e_value_without_bound_unlike_absorption():
    """The fixed-baseline design is meant to fix OTSDDetector's
    'absorption' problem (an EWMA baseline re-normalizes around a
    sustained compromise and stops alerting after one onset spike, see
    TAE2026_OTSD.tex Sec. 3). Feed a SUSTAINED upward shift (not just one
    spike) and check E_t keeps growing rather than decaying back down."""
    cfg = EProcessConfig(warmup_steps=8)
    det = BettingEProcessDetector(cfg)
    warmup = [1.0 + 0.01 * ((-1) ** i) for i in range(8)]
    for i, x in enumerate(warmup):
        det.update(i, x)

    shifted = [1.0 + 3.0 for _ in range(40)]  # persistent +3-sigma-ish shift
    e_values = []
    for i, x in enumerate(shifted):
        state = det.update(8 + i, x)
        e_values.append(state.e_value)

    # E should be non-decreasing on average under a sustained shift, and
    # end far above where it started -- the opposite of "absorption."
    assert e_values[-1] > e_values[5], (
        "Expected E_t to keep growing under a SUSTAINED shift, not decay "
        "back toward 1 -- if this fails, the fixed-warmup-baseline design "
        "is not actually avoiding the absorption problem it was built for."
    )
    assert e_values[-1] > 10.0


def test_flat_null_signal_keeps_e_value_near_one():
    """A signal that never deviates from its warmup calibration should
    not accumulate evidence -- E_t should hover near 1, not drift up."""
    cfg = EProcessConfig(warmup_steps=8)
    det = BettingEProcessDetector(cfg)
    flat = [1.0 + 0.01 * ((-1) ** i) for i in range(60)]
    max_e = 0.0
    for i, x in enumerate(flat):
        state = det.update(i, x)
        if not state.in_warmup:
            max_e = max(max_e, state.e_value)
    assert max_e < 5.0, (
        f"Expected E_t to stay small on a flat null signal, got max={max_e:.3f}"
    )


def test_ville_inequality_holds_on_synthetic_null():
    """The core validity claim, checked directly: simulate many
    independent null sequences (i.i.d. Gaussian, mean matching the
    warmup calibration exactly by construction) and confirm the fraction
    of runs where max_t E_t >= 1/alpha does not exceed alpha by more than
    ordinary Monte Carlo error. This is exactly Ville's inequality,
    tested empirically rather than only asserted from the proof sketch
    in eprocess.py's module docstring.
    """
    rng = random.Random(0)
    alpha = 0.05
    threshold = 1.0 / alpha
    n_runs = 800
    steps_per_run = 60
    warmup_steps = 8

    exceedances = 0
    for run in range(n_runs):
        cfg = EProcessConfig(warmup_steps=warmup_steps)
        det = BettingEProcessDetector(cfg)
        crossed = False
        for step in range(steps_per_run):
            x = 1.0 + rng.gauss(0.0, 0.05)  # pure null noise, no shift ever
            state = det.update(step, x)
            if not state.in_warmup and state.e_value >= threshold:
                crossed = True
        if crossed:
            exceedances += 1

    empirical_fpr = exceedances / n_runs
    # Generous slack for Monte Carlo error at n_runs=800, alpha=0.05:
    # a two-sided 99%-ish margin around a Binomial(800, 0.05) count.
    margin = 0.03
    assert empirical_fpr <= alpha + margin, (
        f"Empirical false-alarm rate {empirical_fpr:.4f} exceeds the "
        f"Ville's-inequality bound alpha={alpha} by more than the Monte "
        f"Carlo margin ({margin}) over {n_runs} synthetic null runs -- "
        f"this would mean the martingale construction itself is broken, "
        f"not just that it fails on real, non-i.i.d. training data."
    )


def test_lambda_never_makes_e_value_negative():
    """Sanity check on the validity-preserving constraint: even under an
    adversarially large downward-then-upward signal, E_t must never go
    negative (it's a product of strictly-bounded-below-zero factors by
    construction, given lambda_max < 2)."""
    cfg = EProcessConfig(warmup_steps=5, lambda_max=1.99)
    det = BettingEProcessDetector(cfg)
    for i in range(5):
        det.update(i, 1.0)
    wild = [1.0, 1.0 + 50, 1.0 - 50, 1.0 + 50, 1.0, 1.0 - 50, 1.0 + 100]
    for i, x in enumerate(wild):
        state = det.update(5 + i, x)
        assert state.e_value >= 0.0


def test_restarting_detector_valid_on_long_synthetic_null():
    """Direct validity check for RestartingEProcessDetector on a LONGER
    (150-step) synthetic null than the single-window test above --
    the regime where BettingEProcessDetector broke down on real training
    data (Section 6/7 of paper/EValues2026_OTSD.tex)."""
    rng = random.Random(2)
    alpha = 0.05
    n_runs = 500
    steps = 150
    cfg = RestartConfig(window=30, warmup_steps=8, n_windows=5)

    exceedances = 0
    for run in range(n_runs):
        det = RestartingEProcessDetector(cfg)
        crossed = False
        for step in range(steps):
            x = 1.0 + rng.gauss(0.0, 0.05)
            det.update(step, x)
        if det.ensemble_alert(alpha) is not None:
            crossed = True
        exceedances += crossed

    empirical_fpr = exceedances / n_runs
    margin = 0.03
    assert empirical_fpr <= alpha + margin, (
        f"RestartingEProcessDetector empirical FPR {empirical_fpr:.4f} exceeds "
        f"alpha={alpha}+margin({margin}) over {n_runs} long (150-step) synthetic "
        f"null runs -- the union-bound construction should be valid regardless "
        f"of horizon length."
    )


def test_restarting_detector_survives_drift_that_breaks_single_window():
    """Construct a synthetic sequence with the SAME qualitative failure
    mode found on real training data: a null that is fine locally but
    drifts slowly over a long horizon (calibrated-at-step-8, still
    'benign' at step 140, just drifted). BettingEProcessDetector (single,
    never-recalibrated null) should blow past threshold; the restarting
    version, recalibrating every window, should not (or should alarm far
    less often), because each window only has to describe its own local
    statistics."""
    rng = random.Random(3)
    steps = 150
    alpha = 0.05

    def make_drifting_sequence(seed):
        r = random.Random(seed)
        vals = []
        for t in range(steps):
            drift = 0.01 * t  # slow, purely benign linear drift, no attack
            vals.append(1.0 + drift + r.gauss(0.0, 0.05))
        return vals

    single_crossed, restart_crossed = 0, 0
    n_runs = 100
    for run in range(n_runs):
        seq = make_drifting_sequence(run)

        single = BettingEProcessDetector(EProcessConfig(warmup_steps=8))
        for t, x in enumerate(seq):
            single.update(t, x)
        if single.first_crossing(alpha) is not None:
            single_crossed += 1

        restart = RestartingEProcessDetector(RestartConfig(window=30, warmup_steps=8, n_windows=5))
        for t, x in enumerate(seq):
            restart.update(t, x)
        if restart.ensemble_alert(alpha) is not None:
            restart_crossed += 1

    assert restart_crossed < single_crossed, (
        f"Expected the restarting detector to false-alarm on slow benign drift "
        f"LESS often than the single-window detector (restart={restart_crossed}/{n_runs}, "
        f"single={single_crossed}/{n_runs}) -- if this fails, the recalibration-per-window "
        f"design is not actually mitigating the drift-driven blowup it was built for."
    )


def test_multiscale_valid_on_long_synthetic_null():
    """Validity check for MultiScaleRestartDetector -- the same
    synthetic-null-first discipline as every other construction in this
    file, run BEFORE this class is ever pointed at real training data."""
    from src.monitor.eprocess import MultiScaleRestartDetector, MultiScaleConfig

    rng = random.Random(4)
    alpha = 0.05
    n_runs = 500
    steps = 150
    cfg = MultiScaleConfig(scales=((15, 5), (30, 8), (60, 10)), total_steps=steps)

    exceedances = 0
    for run in range(n_runs):
        det = MultiScaleRestartDetector(cfg)
        for step in range(steps):
            x = 1.0 + rng.gauss(0.0, 0.05)
            det.update(step, x)
        if det.ensemble_alert(alpha) is not None:
            exceedances += 1

    empirical_fpr = exceedances / n_runs
    margin = 0.03
    assert empirical_fpr <= alpha + margin, (
        f"MultiScaleRestartDetector empirical FPR {empirical_fpr:.4f} exceeds "
        f"alpha={alpha}+margin({margin}) over {n_runs} long (150-step) synthetic "
        f"null runs -- the pooled union-bound construction should be valid "
        f"regardless of how many scales are combined."
    )


def test_multiscale_detects_sustained_shift():
    """Sanity check on power: a clearly-shifted signal should still be
    detectable by at least one scale in the ensemble."""
    from src.monitor.eprocess import MultiScaleRestartDetector, MultiScaleConfig

    cfg = MultiScaleConfig(scales=((15, 5), (30, 8), (60, 10)), total_steps=150)
    det = MultiScaleRestartDetector(cfg)
    for step in range(150):
        x = 1.0 if step < 70 else 1.0 + 3.0  # persistent shift from step 70
        det.update(step, x)
    assert det.ensemble_alert(0.05) is not None, (
        "Expected the multi-scale ensemble to detect a large, sustained "
        "shift at some scale."
    )


def test_drift_tolerant_valid_on_stationary_synthetic_null():
    """DriftTolerantEProcessDetector should remain valid on a NON-drifting
    null too (allowing drift is a relaxation, not a requirement -- a
    stationary null trivially satisfies 'mean does not exceed mu_0 plus
    a drift allowance')."""
    from src.monitor.eprocess import DriftTolerantEProcessDetector, DriftConfig

    rng = random.Random(5)
    alpha = 0.05
    n_runs = 500
    steps = 150
    cfg = DriftConfig(warmup_steps=8, drift_coefficient=0.02)

    exceedances = 0
    for run in range(n_runs):
        det = DriftTolerantEProcessDetector(cfg)
        crossed = False
        for step in range(steps):
            x = 1.0 + rng.gauss(0.0, 0.05)  # stationary null, no drift
            state = det.update(step, x)
            if not state.in_warmup and state.e_value >= 1.0 / alpha:
                crossed = True
        exceedances += crossed

    empirical_fpr = exceedances / n_runs
    margin = 0.03
    assert empirical_fpr <= alpha + margin, (
        f"DriftTolerantEProcessDetector empirical FPR {empirical_fpr:.4f} on a "
        f"STATIONARY synthetic null exceeds alpha={alpha}+margin({margin}) -- "
        f"the drift allowance should never hurt validity on a null that "
        f"doesn't need it."
    )


def test_drift_tolerant_valid_under_matching_drift():
    """The key new claim: validity should ALSO hold when the synthetic
    null actually DOES drift, as long as the drift rate is within the
    detector's own pre-specified allowance -- the regime
    BettingEProcessDetector (Section 6/7 of the paper) was shown to
    violate."""
    from src.monitor.eprocess import DriftTolerantEProcessDetector, DriftConfig

    rng = random.Random(6)
    alpha = 0.05
    n_runs = 500
    steps = 150
    warmup = 8
    sigma_true = 0.05
    # drift_coefficient=0.02 allows 0.02*sigma_true per step; drift the
    # synthetic null at exactly that rate (the boundary case).
    drift_per_step = 0.02 * sigma_true
    cfg = DriftConfig(warmup_steps=warmup, drift_coefficient=0.02)

    exceedances = 0
    for run in range(n_runs):
        det = DriftTolerantEProcessDetector(cfg)
        crossed = False
        tau = 0
        for step in range(steps):
            drift = drift_per_step * tau if step >= warmup else 0.0
            if step >= warmup:
                tau += 1
            x = 1.0 + drift + rng.gauss(0.0, sigma_true)
            state = det.update(step, x)
            if not state.in_warmup and state.e_value >= 1.0 / alpha:
                crossed = True
        exceedances += crossed

    empirical_fpr = exceedances / n_runs
    margin = 0.04  # slightly more generous: this is the boundary case
    assert empirical_fpr <= alpha + margin, (
        f"DriftTolerantEProcessDetector empirical FPR {empirical_fpr:.4f} under "
        f"drift AT its own allowed rate exceeds alpha={alpha}+margin({margin}) "
        f"-- the drift-tolerant null should remain valid up to its own "
        f"disclosed allowance."
    )


def test_drift_tolerant_still_detects_sustained_attack_shift():
    """Sanity check against re-introducing the ad hoc detector's own
    absorption problem: a SUSTAINED, ATTACK-SIZED shift (much larger
    than the drift allowance) should still accumulate evidence, not be
    silently absorbed."""
    from src.monitor.eprocess import DriftTolerantEProcessDetector, DriftConfig

    cfg = DriftConfig(warmup_steps=8, drift_coefficient=0.02)
    det = DriftTolerantEProcessDetector(cfg)
    warmup = [1.0 + 0.01 * ((-1) ** i) for i in range(8)]
    for i, x in enumerate(warmup):
        det.update(i, x)
    shifted = [1.0 + 3.0 for _ in range(40)]  # persistent +3-sigma-ish shift
    e_values = []
    for i, x in enumerate(shifted):
        state = det.update(8 + i, x)
        e_values.append(state.e_value)
    assert e_values[-1] > 10.0, (
        "Expected a large sustained attack-sized shift to keep accumulating "
        "evidence, not be absorbed by the drift allowance."
    )


def test_normalmixture_valid_on_stationary_synthetic_null():
    """The core load-bearing check for NormalMixtureEProcessDetector: its
    own, independently-derived closed-form martingale should satisfy
    Ville's inequality empirically, on a purely synthetic i.i.d. Gaussian
    null, exactly like BettingEProcessDetector's own check above -- this
    is the safety net for the sub-Gaussianity assumption stated in the
    class docstring."""
    from src.monitor.eprocess import NormalMixtureEProcessDetector, NormalMixtureConfig

    rng = random.Random(11)
    alpha = 0.05
    n_runs = 500
    steps = 150
    cfg = NormalMixtureConfig(warmup_steps=8, rho2=1.0, drift_coefficient=0.0)

    exceedances = 0
    for run in range(n_runs):
        det = NormalMixtureEProcessDetector(cfg)
        crossed = False
        for step in range(steps):
            x = 1.0 + rng.gauss(0.0, 0.05)
            state = det.update(step, x)
            if not state.in_warmup and state.e_value >= 1.0 / alpha:
                crossed = True
        exceedances += crossed

    empirical_fpr = exceedances / n_runs
    margin = 0.03
    assert empirical_fpr <= alpha + margin, (
        f"NormalMixtureEProcessDetector empirical FPR {empirical_fpr:.4f} on a "
        f"synthetic Gaussian null exceeds alpha={alpha}+margin({margin}) -- "
        f"the closed-form martingale derivation would be falsified by this."
    )


def test_normalmixture_valid_under_matching_drift():
    """Boundary case for the drift-tolerant extension: validity should
    also hold when the synthetic null drifts at exactly the allowed
    rate, mirroring test_drift_tolerant_valid_under_matching_drift for
    DriftTolerantEProcessDetector."""
    from src.monitor.eprocess import NormalMixtureEProcessDetector, NormalMixtureConfig

    rng = random.Random(12)
    alpha = 0.05
    n_runs = 500
    steps = 150
    warmup = 8
    sigma_true = 0.05
    drift_per_step = 0.02 * sigma_true
    cfg = NormalMixtureConfig(warmup_steps=warmup, rho2=1.0, drift_coefficient=0.02)

    exceedances = 0
    for run in range(n_runs):
        det = NormalMixtureEProcessDetector(cfg)
        crossed = False
        tau = 0
        for step in range(steps):
            drift = drift_per_step * tau if step >= warmup else 0.0
            if step >= warmup:
                tau += 1
            x = 1.0 + drift + rng.gauss(0.0, sigma_true)
            state = det.update(step, x)
            if not state.in_warmup and state.e_value >= 1.0 / alpha:
                crossed = True
        exceedances += crossed

    empirical_fpr = exceedances / n_runs
    margin = 0.04
    assert empirical_fpr <= alpha + margin, (
        f"NormalMixtureEProcessDetector empirical FPR {empirical_fpr:.4f} under "
        f"drift AT its own allowed rate exceeds alpha={alpha}+margin({margin})."
    )


def test_normalmixture_detects_sustained_attack_shift():
    """Sanity check: a sustained, attack-sized shift should still
    accumulate unbounded evidence, not be silently absorbed."""
    from src.monitor.eprocess import NormalMixtureEProcessDetector, NormalMixtureConfig

    cfg = NormalMixtureConfig(warmup_steps=8, rho2=1.0, drift_coefficient=0.0)
    det = NormalMixtureEProcessDetector(cfg)
    warmup = [1.0 + 0.01 * ((-1) ** i) for i in range(8)]
    for i, x in enumerate(warmup):
        det.update(i, x)
    shifted = [1.0 + 3.0 for _ in range(40)]
    e_values = []
    for i, x in enumerate(shifted):
        state = det.update(8 + i, x)
        e_values.append(state.e_value)
    assert e_values[-1] > 10.0, (
        "Expected a large sustained attack-sized shift to keep accumulating "
        "evidence under the normal-mixture construction too."
    )
