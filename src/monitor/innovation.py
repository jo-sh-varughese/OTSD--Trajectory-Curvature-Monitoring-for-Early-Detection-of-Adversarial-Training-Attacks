"""
innovation.py -- Innovation e-detector (IED): a drift-aware, anytime-valid
monitor for a non-stationary score stream.

Two independent design axes (a 2x2 ablation in the paper):

  null      : "fixed"    -- H0: E[C_t | past] <= mu0 (calibrated once from
                            warmup with a conservative tolerance bound).
                            Any benign drift violates it (Sec. VIII of the paper).
              "forecast" -- INNOVATION NULL: E[C_t - f_t | past] <= 0 where
                            f_t is a *predictable* forecast built from
                            C_1..C_{t-1-gap}. Benign drift that the forecaster
                            tracks is no longer a null violation.
  evidence  : "cumulative" -- classical betting e-process, threshold 1/alpha,
                            P(ever alarm) <= alpha (Ville).
              "sr"         -- Shiryaev-Roberts e-detector (Shin, Ramdas &
                            Rinaldo, arXiv:2203.03532): sum of betting
                            e-processes restarted at every time. E_inf[N] >=
                            1/alpha (their Thm 2.4), and for any horizon T
                            P(N <= T) <= alpha*T (Markov on M_{N^T}), so the
                            horizon-calibrated threshold is T/alpha.

Validity of every variant follows from: each restarted product
prod_{s=j..t}(1 + lambda_k (Y_s - 1/2)) is a nonnegative supermartingale
under the null (fixed lambda_k, Y_s in [0,1], E[Y_s - 1/2 | past] <= 0), and
fixed-weight sums of e-processes/e-detectors are e-processes/e-detectors.
The forecast f_t and scale s_t are functions of the past only (predictable).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import math
import numpy as np
from scipy import stats

from .eprocess import _conservative_null_params


@dataclass
class IEDConfig:
    null: str = "forecast"          # "forecast" | "fixed"
    evidence: str = "sr"            # "sr" | "cumulative"
    # fixed-null calibration
    warmup_steps: int = 30
    calib_delta: float = 0.10
    # forecast-null parameters
    fit_window: int = 20            # points used by the local-linear forecaster
    gap: int = 0                    # guard gap between fit data and forecast target
    scale_window: int = 30          # realized residuals used for the scale
    poly: int = 1                   # forecaster polynomial degree (1 = local linear, 2 = local quadratic)
    incr_floor: float = 0.0         # scale >= incr_floor * median |x_s - x_{s-1}| over scale_window (0 = off)
    min_resid: int = 8              # residuals needed before betting starts
    scale_delta: float = 0.10       # chi^2 inflation budget for scale uncertainty
    # score handling
    transform: str = "log"          # "log" (variance-stabilizing; drops non-positive/missing) | "none"
    sides: str = "two"              # "two": average of upper and lower e-processes | "up"
    # evidence type
    bet: str = "bounded"            # "bounded": 1+lam*(Y-1/2);  "subgauss": exp(lam*z - lam^2/2)
    sg_lmax: float = 1.0            # largest lambda for the sub-Gaussian mixture
    # betting
    B: float = 5.0
    lambda_max: float = 1.99
    n_quad: int = 41
    rho2: float = 1.0
    min_std: float = 1e-6


@dataclass
class IEDState:
    step: int
    raw: float
    y: float
    log_stat: float
    active: bool


def _halfnormal_grid(n: int, lam_max: float, rho2: float):
    lam = lam_max * (np.arange(1, n + 1) / n)
    w = np.exp(-lam ** 2 / (2.0 * rho2))
    return lam, w / w.sum()


class InnovationEDetector:
    def __init__(self, cfg: Optional[IEDConfig] = None):
        self.cfg = cfg or IEDConfig()
        lmax = self.cfg.sg_lmax if self.cfg.bet == "subgauss" else self.cfg.lambda_max
        self.lam, self.w = _halfnormal_grid(self.cfg.n_quad, lmax, self.cfg.rho2)
        self.logw = np.log(self.w)
        self._logR = np.full(self.cfg.n_quad, -np.inf)   # upper-side log wealth / SR statistic per lambda
        self._logRd = np.full(self.cfg.n_quad, -np.inf)  # lower-side
        self._x: List[float] = []
        self._resid: List[float] = []
        self._hist: List[IEDState] = []
        self._mu0 = self._sd0 = None
        self._mu_lo = None
        self._zlog = []                      # (step, unclipped standardized residual), forecast mode
        self._infl = {}

    # -- predictable ingredients ------------------------------------------
    def _forecast(self, t: int) -> Optional[float]:
        c = self.cfg
        hi = t - c.gap                      # exclusive end of fit data
        lo = hi - c.fit_window
        if lo < 0:
            return None
        xs = np.arange(lo, hi, dtype=float) - (hi - 1)        # centered at last fit point
        ys = np.asarray(self._x[lo:hi])
        if c.poly == 1:
            xm, ym = xs.mean(), ys.mean()
            b = ((xs - xm) * (ys - ym)).sum() / ((xs - xm) ** 2).sum()
            return ym + b * ((t - (hi - 1)) - xm)
        A = np.vander(xs, c.poly + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
        tt = float(t - (hi - 1))
        return float(sum(coef[k] * tt ** k for k in range(c.poly + 1)))

    def _scale(self) -> Optional[float]:
        c = self.cfg
        r = np.asarray(self._resid[-c.scale_window:])
        n = len(r)
        if n < c.min_resid:
            return None
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        infl = self._infl.get(n)
        if infl is None:
            infl = self._infl[n] = math.sqrt((n - 1) / stats.chi2.ppf(c.scale_delta / 2, n - 1))
        s = s * infl
        if c.incr_floor > 0 and len(self._x) > 2:
            dx = np.abs(np.diff(np.asarray(self._x[-(c.scale_window + 1):])))
            s = max(s, c.incr_floor * float(np.median(dx)))
        return max(s, c.min_std)

    # -- main update ------------------------------------------------------
    def _advance(self, logR, y, z=0.0):
        if self.cfg.bet == "subgauss":
            step_log = self.lam * z - 0.5 * self.lam ** 2
        else:
            step_log = np.log1p(self.lam * (y - 0.5))
        if self.cfg.evidence == "sr":
            return np.logaddexp(0.0, logR) + step_log
        base = np.where(np.isfinite(logR), logR, 0.0)
        return base + step_log

    def _combine(self):
        arrs = [self._logR + self.logw]
        if self.cfg.sides == "two":
            arrs.append(self._logRd + self.logw)
        allv = np.concatenate(arrs)
        m = np.max(allv)
        if not np.isfinite(m):
            return -np.inf
        tot = float(m + np.log(np.exp(allv - m).sum()))
        return tot - (math.log(2.0) if self.cfg.sides == "two" else 0.0)

    def update(self, step: int, raw: float) -> IEDState:
        c = self.cfg
        if c.transform == "log":
            if not raw > 1e-9:                       # missing / non-positive score: no information
                st = IEDState(step, raw, 0.5, self._hist[-1].log_stat if self._hist else -np.inf, False)
                self._hist.append(st)
                return st
            x = math.log(raw)
        else:
            x = raw
        t = len(self._x)
        y = 0.5
        active = False
        z_up = z_dn = 0.0
        if c.null == "fixed":
            if t == c.warmup_steps:
                w = np.asarray(self._x[:c.warmup_steps])
                self._mu0, self._sd0 = _conservative_null_params(list(w), c.calib_delta, c.min_std)
                self._mu_lo = 2.0 * float(w.mean()) - self._mu0      # mirror of the upper tolerance bound
            if self._mu0 is not None:
                active = True
                z_up = float(np.clip((x - self._mu0) / self._sd0, -c.B, c.B))       # upper side: centre = upper bound
                z_dn = float(np.clip((self._mu_lo - x) / self._sd0, -c.B, c.B))     # lower side: centre = lower bound
        else:
            f = self._forecast(t)
            if f is not None:
                r = x - f
                s = self._scale()
                if s is not None:
                    active = True
                    z_up = float(np.clip(r / s, -c.B, c.B)); z_dn = -z_up
                    self._zlog.append((step, float(r / s)))      # unclipped, for diagnostics / SPC charts
                self._resid.append(r)          # realized residual joins history AFTER use
        if active:
            y = (z_up + c.B) / (2 * c.B)
            self._logR = self._advance(self._logR, y, z_up)
            if c.sides == "two":
                self._logRd = self._advance(self._logRd, (z_dn + c.B) / (2 * c.B), z_dn)
        self._x.append(x)
        st = IEDState(step, raw, y, self._combine(), active)
        self._hist.append(st)
        return st

    # -- readouts ---------------------------------------------------------
    def history(self) -> List[IEDState]:
        return list(self._hist)

    def first_crossing(self, threshold: float, start: int = 0) -> Optional[int]:
        lt = math.log(threshold)
        for s in self._hist:
            if s.active and s.step >= start and s.log_stat >= lt:
                return s.step
        return None

    def n_active(self) -> int:
        return sum(1 for s in self._hist if s.active)
