"""Sanity tests for the SPC baseline charts and the residual log exposed by the innovation detector."""
import numpy as np

from src.monitor.spc import chart_statistics, raw_z, LIMITS
from src.monitor.innovation import InnovationEDetector, IEDConfig


def test_charts_quiet_on_in_control_noise_and_loud_on_shift():
    rng = np.random.default_rng(0)
    calm = chart_statistics(rng.normal(0, 1, 200))
    assert calm["cusum"].max() < LIMITS["cusum"] + 3          # in-control: no sustained excursions
    shifted = chart_statistics(np.r_[rng.normal(0, 1, 100), rng.normal(2.5, 1, 100)])
    assert shifted["cusum"].max() >= LIMITS["cusum"]
    assert shifted["ewma"].max() >= LIMITS["ewma"]


def test_chart_statistics_are_two_sided():
    rng = np.random.default_rng(1)
    z = np.r_[rng.normal(0, 1, 100), rng.normal(-2.5, 1, 100)]
    assert chart_statistics(z)["cusum"].max() >= LIMITS["cusum"]


def test_raw_z_standardizes_by_warmup():
    x = np.r_[np.full(30, 1.0) + 0.1 * np.sin(np.arange(30)), np.full(10, 3.0)]
    idx, z = raw_z(x, warmup=30)
    assert idx[0] == 30 and len(z) == 10 and z.mean() > 5


def test_innovation_detector_exposes_unclipped_residuals():
    rng = np.random.default_rng(2)
    d = InnovationEDetector(IEDConfig(null="forecast", evidence="cumulative", poly=2, incr_floor=1.0,
                                      fit_window=20, B=3.0, rho2=10.0))
    for t, v in enumerate(np.exp(1 + rng.normal(0, 0.3, 120))):
        d.update(t, float(v))
    steps = [s for s, _ in d._zlog]
    assert len(steps) == d.n_active() and steps == sorted(steps)
    assert abs(np.mean([z for _, z in d._zlog])) < 0.3
