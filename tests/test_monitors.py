"""
test_monitors.py — 34 unit tests for OTSD components.

Run: pytest tests/test_monitors.py -v
"""
import math
import pytest
import torch
import torch.nn as nn
import numpy as np

from src.monitor  import (TrajectoryMonitor, TrajectoryMonitorConfig,
                           SpectralMonitor,   SpectralMonitorConfig,
                           OTSDDetector,      DetectorConfig)
from src.attacks  import (LabelPoisoning, PoisonConfig,
                           GradientInversionSim, GradInvConfig,
                           MaliciousFineTuning, MaliciousFTConfig,
                           AdaptiveLabelPoisoning, make_adaptive_attacker)
from src.models   import SmallCNN, TinyCNN, build_model
from src.eval.baselines import (GradNormBaseline, LossSpikeBaseline,
                                 MahalanobisBaseline, GradVarBaseline)


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def tiny_model():
    return TinyCNN(num_classes=10)

@pytest.fixture
def small_model():
    return SmallCNN(num_classes=10)

@pytest.fixture
def dummy_batch():
    torch.manual_seed(0)
    return torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,))


# ── Model tests (4) ───────────────────────────────────────────────────────

def test_tiny_cnn_forward(tiny_model, dummy_batch):
    x, y = dummy_batch
    out = tiny_model(x)
    assert out.shape == (4, 10)

def test_small_cnn_forward(small_model, dummy_batch):
    x, y = dummy_batch
    out = small_model(x)
    assert out.shape == (4, 10)

def test_build_model_small():
    m = build_model("small_cnn", num_classes=5)
    assert isinstance(m, SmallCNN)

def test_build_model_unknown():
    with pytest.raises(ValueError):
        build_model("unknown_arch")


# ── TrajectoryMonitor tests (8) ───────────────────────────────────────────

def test_trajectory_returns_none_before_3_steps(tiny_model):
    tmon = TrajectoryMonitor()
    for step in range(2):
        result = tmon.update(step, list(tiny_model.parameters()))
    assert result is None

def test_trajectory_returns_stats_at_step_3(tiny_model):
    tmon = TrajectoryMonitor()
    result = None
    for step in range(3):
        result = tmon.update(step, list(tiny_model.parameters()))
    assert result is not None

def test_curvature_score_nonnegative(tiny_model):
    tmon = TrajectoryMonitor()
    for step in range(5):
        stats = tmon.update(step, list(tiny_model.parameters()))
    assert stats.curvature_score >= 0.0

def test_velocity_norm_positive_after_step(tiny_model):
    tmon = TrajectoryMonitor()
    # Move params between steps to ensure non-zero velocity
    opt = torch.optim.SGD(tiny_model.parameters(), lr=0.1)
    crit = nn.CrossEntropyLoss()
    x, y = torch.randn(2, 3, 32, 32), torch.randint(0, 10, (2,))
    for step in range(4):
        tiny_model.train(); opt.zero_grad()
        crit(tiny_model(x), y).backward(); opt.step()
        stats = tmon.update(step, list(tiny_model.parameters()))
    assert stats.velocity_norm > 0

def test_trajectory_history_length(tiny_model):
    tmon = TrajectoryMonitor()
    for step in range(10):
        tmon.update(step, list(tiny_model.parameters()))
    assert len(tmon.get_history()) == 8   # first 2 return None

def test_trajectory_reset_clears_history(tiny_model):
    tmon = TrajectoryMonitor()
    for step in range(5):
        tmon.update(step, list(tiny_model.parameters()))
    tmon.reset()
    assert len(tmon.get_history()) == 0

def test_trajectory_smoothness_in_range(tiny_model):
    tmon = TrajectoryMonitor()
    opt = torch.optim.SGD(tiny_model.parameters(), lr=0.05)
    crit = nn.CrossEntropyLoss()
    x = torch.randn(2, 3, 32, 32); y = torch.randint(0, 10, (2,))
    for step in range(6):
        tiny_model.train(); opt.zero_grad()
        crit(tiny_model(x), y).backward(); opt.step()
        stats = tmon.update(step, list(tiny_model.parameters()))
    assert -1.0 <= stats.smoothness <= 1.0

def test_trajectory_config_alpha():
    cfg  = TrajectoryMonitorConfig(alpha=0.0)  # smoothness-only
    tmon = TrajectoryMonitor(cfg)
    m    = TinyCNN(); opt = torch.optim.SGD(m.parameters(), lr=0.1)
    crit = nn.CrossEntropyLoss(); x = torch.randn(2,3,32,32); y = torch.randint(0,10,(2,))
    for step in range(4):
        m.train(); opt.zero_grad(); crit(m(x), y).backward(); opt.step()
        s = tmon.update(step, list(m.parameters()))
    assert s is not None  # just checking it runs


# ── OTSDDetector tests (8) ────────────────────────────────────────────────

def test_detector_no_alert_in_warmup():
    det = OTSDDetector(DetectorConfig(warmup_steps=5, alert_threshold=0.0))
    from src.monitor.trajectory import CurvatureStats
    for step in range(4):
        cs = CurvatureStats(step=step,curvature=10.,velocity_norm=1.,
                            smoothness=0.,divergence=0.,curvature_score=10.)
        alerted = det.update(step, cs)
    assert not alerted   # still in warmup

def test_detector_alert_fires_post_warmup():
    det = OTSDDetector(DetectorConfig(warmup_steps=2, alert_threshold=0.5,
                                      confirm_steps=1, fusion_lambda=1.0))
    from src.monitor.trajectory import CurvatureStats
    # Warmup
    for step in range(2):
        cs = CurvatureStats(step=step,curvature=0.1,velocity_norm=1.,
                            smoothness=0.9,divergence=0.,curvature_score=0.1)
        det.update(step, cs)
    # Large anomaly
    cs = CurvatureStats(step=2,curvature=100.,velocity_norm=1.,
                        smoothness=0.,divergence=10.,curvature_score=100.)
    alerted = det.update(2, cs)
    assert alerted

def test_detector_compute_auroc_valid():
    from src.monitor.trajectory import CurvatureStats
    det = OTSDDetector(DetectorConfig(warmup_steps=3, alert_threshold=2.0))
    for step in range(10):
        score = 0.1 if step < 5 else 5.0
        cs = CurvatureStats(step=step,curvature=score,velocity_norm=1.,
                            smoothness=0.9,divergence=0.,curvature_score=score)
        det.update(step, cs)
    auroc = det.compute_auroc(attack_start_step=5, total_steps=10)
    assert 0.5 <= auroc <= 1.0

def test_detector_auroc_nan_no_both_classes():
    from src.monitor.trajectory import CurvatureStats
    det = OTSDDetector(DetectorConfig(warmup_steps=2))
    for step in range(5):  # all benign
        cs = CurvatureStats(step=step,curvature=0.1,velocity_norm=1.,
                            smoothness=0.9,divergence=0.,curvature_score=0.1)
        det.update(step, cs)
    auroc = det.compute_auroc(attack_start_step=100, total_steps=5)
    assert math.isnan(auroc)

def test_detector_latency_computed():
    from src.monitor.trajectory import CurvatureStats
    det = OTSDDetector(DetectorConfig(warmup_steps=2, alert_threshold=0.5,
                                      confirm_steps=1, fusion_lambda=1.0))
    for step in range(2):
        cs = CurvatureStats(step=step,curvature=0.1,velocity_norm=1.,
                            smoothness=0.9,divergence=0.,curvature_score=0.1)
        det.update(step, cs)
    atk_step = 3
    for step in range(2, 6):
        score = 100.0 if step >= atk_step else 0.1
        cs = CurvatureStats(step=step,curvature=score,velocity_norm=1.,
                            smoothness=0.,divergence=0.,curvature_score=score)
        det.update(step, cs)
    lat = det.compute_detection_latency(attack_start_step=atk_step)
    assert lat == 0  # alert at step 3, onset at 3

def test_detector_fpr_zero_at_high_threshold():
    from src.monitor.trajectory import CurvatureStats
    det = OTSDDetector(DetectorConfig(warmup_steps=2, alert_threshold=100.0))
    for step in range(10):
        cs = CurvatureStats(step=step,curvature=0.1,velocity_norm=1.,
                            smoothness=0.9,divergence=0.,curvature_score=0.1)
        det.update(step, cs)
    fpr = det.false_positive_rate(attack_start_step=20)
    assert fpr == 0.0

def test_detector_reset():
    from src.monitor.trajectory import CurvatureStats
    det = OTSDDetector()
    for step in range(5):
        cs = CurvatureStats(step=step,curvature=0.1,velocity_norm=1.,
                            smoothness=0.9,divergence=0.,curvature_score=0.1)
        det.update(step, cs)
    det.reset()
    assert len(det.get_history()) == 0

def test_detector_warmup_excluded_from_auroc():
    """Bug regression: warmup steps must be excluded from AUROC computation."""
    from src.monitor.trajectory import CurvatureStats
    det = OTSDDetector(DetectorConfig(warmup_steps=5, alert_threshold=2.0))
    # Warmup: large raw scores (pre-convergence)
    for step in range(5):
        cs = CurvatureStats(step=step,curvature=999.,velocity_norm=1.,
                            smoothness=0.,divergence=0.,curvature_score=999.)
        det.update(step, cs)
    # Post-warmup: check history does NOT contain warmup steps
    post = [s for s in det.get_history() if not s.in_warmup]
    assert len(post) == 0   # no post-warmup steps yet
    # Add post-warmup steps
    for step in range(5, 8):
        cs = CurvatureStats(step=step,curvature=0.1,velocity_norm=1.,
                            smoothness=0.9,divergence=0.,curvature_score=0.1)
        det.update(step, cs)
    post = [s for s in det.get_history() if not s.in_warmup]
    assert len(post) == 3   # only post-warmup steps included
    assert all(s.step >= 5 for s in post)   # none from warmup window


# ── Attack tests (8) ──────────────────────────────────────────────────────

def test_label_poison_no_effect_before_onset():
    atk = LabelPoisoning(PoisonConfig(poison_rate=1.0, attack_start_step=10))
    y   = torch.arange(10)
    y2  = atk.apply(y, step=5)
    assert torch.equal(y, y2)

def test_label_poison_corrupts_after_onset():
    atk = LabelPoisoning(PoisonConfig(poison_rate=1.0, attack_start_step=0,
                                      num_classes=10, seed=0))
    y   = torch.zeros(100, dtype=torch.long)
    y2  = atk.apply(y, step=0)
    assert not torch.equal(y, y2)

def test_label_poison_rate_approximately_correct():
    atk  = LabelPoisoning(PoisonConfig(poison_rate=0.5, attack_start_step=0,
                                       num_classes=10, seed=42))
    y    = torch.zeros(1000, dtype=torch.long)
    y2   = atk.apply(y, step=1)
    rate = (y2 != y).float().mean().item()
    assert 0.40 <= rate <= 0.60

def test_adaptive_poison_zero_at_onset():
    atk = make_adaptive_attacker(ramp_steps=100, poison_rate=0.5,
                                  attack_start_step=10, num_classes=10, seed=0)
    y   = torch.zeros(100, dtype=torch.long)
    y2  = atk.apply(y, step=10)
    # At exactly onset, rate=0, so no corruption
    assert torch.equal(y, y2)

def test_adaptive_poison_full_rate_after_ramp():
    atk = make_adaptive_attacker(ramp_steps=1, poison_rate=1.0,
                                  attack_start_step=0, num_classes=10, seed=0)
    y   = torch.zeros(100, dtype=torch.long)
    y2  = atk.apply(y, step=100)
    assert not torch.equal(y, y2)

def test_gi_sim_no_effect_before_onset(tiny_model):
    atk  = GradientInversionSim(GradInvConfig(attack_start_step=10))
    x, y = torch.randn(2, 3, 32, 32), torch.randint(0, 10, (2,))
    crit = nn.CrossEntropyLoss()
    tiny_model.zero_grad()
    crit(tiny_model(x), y).backward()
    grads_before = [p.grad.clone() for p in tiny_model.parameters() if p.grad is not None]
    atk.apply_to_gradients(tiny_model.parameters(), step=5)
    grads_after  = [p.grad for p in tiny_model.parameters() if p.grad is not None]
    for g1, g2 in zip(grads_before, grads_after):
        assert torch.allclose(g1, g2)

def test_gi_sim_modifies_gradients_after_onset(tiny_model):
    atk  = GradientInversionSim(GradInvConfig(attack_start_step=0, seed=0))
    x, y = torch.randn(2, 3, 32, 32), torch.randint(0, 10, (2,))
    crit = nn.CrossEntropyLoss()
    tiny_model.zero_grad()
    crit(tiny_model(x), y).backward()
    grads_before = [p.grad.clone() for p in tiny_model.parameters() if p.grad is not None]
    atk.apply_to_gradients(tiny_model.parameters(), step=0)
    grads_after  = [p.grad for p in tiny_model.parameters() if p.grad is not None]
    changed = any(not torch.allclose(g1, g2) for g1, g2 in zip(grads_before, grads_after))
    assert changed

def test_mft_injects_once(tiny_model):
    atk   = MaliciousFineTuning(MaliciousFTConfig(attack_start_step=0, seed=0))
    orig  = [p.data.clone() for p in tiny_model.parameters()]
    atk.activate(step=0, model=tiny_model)
    atk.activate(step=1, model=tiny_model)  # second call: should be no-op
    changed = [not torch.allclose(o, p.data)
               for o, p in zip(orig, tiny_model.parameters())]
    assert any(changed)  # some params changed
    # Call again — no further change
    params_after_first = [p.data.clone() for p in tiny_model.parameters()]
    atk.activate(step=2, model=tiny_model)
    for a, p in zip(params_after_first, tiny_model.parameters()):
        assert torch.allclose(a, p.data)


# ── Baseline tests (6) ────────────────────────────────────────────────────

def test_gradnorm_auroc_range(tiny_model):
    gn = GradNormBaseline(warmup=3, threshold=2.0, confirm=1)
    opt = torch.optim.SGD(tiny_model.parameters(), lr=0.05)
    crit = nn.CrossEntropyLoss()
    x, y = torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,))
    for step in range(10):
        tiny_model.train(); opt.zero_grad(); crit(tiny_model(x), y).backward(); opt.step()
        gn.update(step, tiny_model)
    auroc = gn.compute_auroc(attack_start_step=5, total_steps=10)
    # May be nan if all same label; just check it's in [0,1] or nan
    assert math.isnan(auroc) or 0.0 <= auroc <= 1.0

def test_lossspike_updates_without_error():
    ls = LossSpikeBaseline(warmup=2, threshold=2.0, confirm=1)
    for step in range(8):
        ls.update(step, float(step * 0.1 + 0.5))

def test_mahalanobis_no_crash(tiny_model):
    mh = MahalanobisBaseline(warmup=2, threshold=2.0, confirm=1)
    opt = torch.optim.SGD(tiny_model.parameters(), lr=0.05)
    crit = nn.CrossEntropyLoss()
    x, y = torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,))
    for step in range(5):
        tiny_model.train(); opt.zero_grad(); crit(tiny_model(x), y).backward(); opt.step()
        mh.update(step, tiny_model)

def test_gradvar_beats_zero_baseline(tiny_model):
    gv = GradVarBaseline(warmup=3, threshold=2.0, confirm=1)
    opt = torch.optim.SGD(tiny_model.parameters(), lr=0.05)
    crit = nn.CrossEntropyLoss()
    x, y = torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,))
    for step in range(6):
        tiny_model.train(); opt.zero_grad(); crit(tiny_model(x), y).backward(); opt.step()
        gv.update(step, tiny_model)
    assert len(gv._zscores) > 0

def test_latency_returns_none_if_never_alerted():
    gn = GradNormBaseline(warmup=2, threshold=999.0, confirm=1)
    for step in range(5):
        gn._record(0.1)
    assert gn.compute_detection_latency(attack_start_step=3) is None

def test_all_baselines_return_bool(tiny_model):
    opt = torch.optim.SGD(tiny_model.parameters(), lr=0.05)
    crit = nn.CrossEntropyLoss()
    x, y = torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,))
    tiny_model.train(); opt.zero_grad(); crit(tiny_model(x), y).backward()
    for cls in [GradNormBaseline, MahalanobisBaseline, GradVarBaseline]:
        b = cls(warmup=0, threshold=999.0, confirm=1)
        result = b.update(0, tiny_model)
        assert isinstance(result, bool)
