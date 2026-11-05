"""
_calibration.py — Shared, scale-correct EWMA baseline for every detector
in this codebase (OTSDDetector, HybridDetector, and the baselines in
src/eval/baselines.py).

Bug this replaces: every detector previously initialized its EWMA variance
to a hardcoded 1.0 and let it decay toward the signal's true scale via the
standard EWMA recursion (var = (1-rho)*var + rho*(x-mu)**2, rho=0.10).
For a raw statistic whose natural scale is much smaller than 1.0 (e.g.
GradVar's step-to-step gradient variance, O(1e-4) to O(1e-8)), this prior
never meaningfully decays within a 35-step run: after 27 steps,
0.9**27 ~= 0.06, i.e. the variance estimate is still ~6% initial-prior-
dominated, keeping the z-score denominator orders of magnitude larger
than the numerator. The result: z-scores for such a statistic can stay
under 0.01 for an entire run even while the RAW statistic swings by 10-20x
at attack onset -- AUROC (a ranking metric) stays perfect because relative
ordering is preserved, while the detector can never cross any realistic
alert threshold and therefore never actually fires. This was caught by
checking whether GradVarBaseline's z-scores ever exceeded its own
configured alert threshold across real runs -- they did not, on any of
the three synthetic attacks -- despite AUROC of 0.66-1.00. AUROC alone
does not tell you a detector is deployable; this class exists so it does
not silently lie about that again.

Fix: collect raw values during the warmup window, then initialize
(mu, var) from their actual sample mean/variance (not an arbitrary
prior). Only start emitting z-scores once this real calibration exists.
"""
from __future__ import annotations
import math
from typing import List, Optional, Tuple


class CalibratedEWMA:
    """
    Usage::

        cal = CalibratedEWMA(warmup_steps=8, decay=0.10)
        for step, raw in enumerate(raw_scores):
            z, in_warmup = cal.update(raw)
    """

    def __init__(self, warmup_steps: int, decay: float = 0.10,
                 eps: float = 1e-8, min_std: float = 1e-6):
        self.warmup_steps = warmup_steps
        self.decay = decay
        self.eps = eps
        self.min_std = min_std   # floor so a near-constant warmup signal
                                  # doesn't produce an exploding z-score
        self._warmup_buf: List[float] = []
        self._mu = 0.0
        self._var = 0.0
        self._n = 0
        self._calibrated = False

    def update(self, x: float) -> Tuple[float, bool]:
        """Returns (abs_z_score, in_warmup). z is 0.0 during warmup.

        Exactly `warmup_steps` calls are marked in_warmup=True (matching
        the pre-fix semantics of `self._n < warmup_steps` checked before
        incrementing); calibration happens using all of them, and the
        FOLLOWING call is the first to receive a real z-score.
        """
        x = float(x)
        if self._n < self.warmup_steps:
            self._warmup_buf.append(x)
            self._n += 1
            if self._n == self.warmup_steps:
                n = len(self._warmup_buf)
                self._mu = sum(self._warmup_buf) / n
                if n > 1:
                    self._var = sum((v - self._mu) ** 2 for v in self._warmup_buf) / (n - 1)
                else:
                    self._var = 0.0
                self._var = max(self._var, self.min_std ** 2)
                self._calibrated = True
            return 0.0, True

        self._mu = (1 - self.decay) * self._mu + self.decay * x
        self._var = (1 - self.decay) * self._var + self.decay * (x - self._mu) ** 2
        self._var = max(self._var, self.min_std ** 2)
        z = abs((x - self._mu) / (math.sqrt(self._var) + self.eps))
        return z, False

    @property
    def calibrated(self) -> bool:
        return self._calibrated
