"""spc.py -- classical statistical-process-control charts, used as baselines for the innovation e-detector.

All charts consume a sequence of standardized values z_t (mean 0, sd 1 when in control):
  * residual charts: z_t = unclipped standardized forecast residual of the innovation detector
    (same forecaster and robust scale), i.e. the "forecaster + SPC chart" alternative;
  * raw charts: z_t = (x_t - mean_warmup) / sd_warmup of the log-score, with the first `warmup` steps
    used to set the in-control level (the textbook procedure, no forecaster).
Native control limits follow textbook defaults and carry no anytime-valid guarantee:
  EWMA: lambda=0.2, limit L=3 sigma_e;  CUSUM: k=0.5, h=5;  Page-Hinkley: delta=0.005, threshold=50.
"""
from __future__ import annotations
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

EWMA_LAMBDA, EWMA_L = 0.2, 3.0
CUSUM_K, CUSUM_H = 0.5, 5.0
PH_DELTA, PH_LAMBDA = 0.005, 50.0

LIMITS = {"ewma": EWMA_L, "cusum": CUSUM_H, "ph": PH_LAMBDA}


def chart_statistics(z: Sequence[float]) -> Dict[str, np.ndarray]:
    """Two-sided chart statistics (larger = more extreme) for a standardized sequence."""
    z = np.asarray(z, dtype=float)
    n = len(z)
    ew = np.zeros(n); e = 0.0
    sig_e = math.sqrt(EWMA_LAMBDA / (2.0 - EWMA_LAMBDA))
    sp = sm = 0.0; cu = np.zeros(n)
    m_up = m_dn = 0.0; min_up = min_dn = 0.0; ph = np.zeros(n)
    for i, v in enumerate(z):
        e = EWMA_LAMBDA * v + (1.0 - EWMA_LAMBDA) * e
        ew[i] = abs(e) / sig_e
        sp = max(0.0, sp + v - CUSUM_K); sm = max(0.0, sm - v - CUSUM_K)
        cu[i] = max(sp, sm)
        m_up += v - PH_DELTA; min_up = min(min_up, m_up)
        m_dn += -v - PH_DELTA; min_dn = min(min_dn, m_dn)
        ph[i] = max(m_up - min_up, m_dn - min_dn)
    return {"ewma": ew, "cusum": cu, "ph": ph}


def raw_z(x_log: Sequence[float], warmup: int = 30) -> Tuple[List[int], np.ndarray]:
    """Standardize the log-score by its warmup mean/sd; returns indices (into x_log) and z for t >= warmup."""
    x = np.asarray(x_log, dtype=float)
    mu, sd = x[:warmup].mean(), max(x[:warmup].std(ddof=1), 1e-6)
    idx = list(range(warmup, len(x)))
    return idx, (x[warmup:] - mu) / sd
