"""
eprocess.py -- Betting-based e-process retrofit for the curvature signal.

Built for the EValues2026_OTSD.tex submission (NeurIPS 2026 "E-Values:
From Statistics to ML" workshop). Motivation, in one sentence: the
existing OTSDDetector (see detector.py) alerts on a heuristic rule
("|z| > tau for n_conf consecutive steps") whose false-positive rate is
only known empirically, on the exact benign distribution it was
calibrated against -- and paper/TAE2026_OTSD.tex / TMLR_OTSD.tex already
disclose that this breaks under a common nuisance non-stationarity (LR
warmup+decay: 35.6% FPR, vs. a 5.2% flat-LR control). An e-process gives
a false-alarm-rate bound that is *proven*, not merely simulated, to hold
uniformly over every possible stopping time -- Ville's inequality --
PROVIDED the assumed null actually holds. This module builds one on top
of the same per-step curvature_score already computed by
TrajectoryMonitor, so it is a drop-in alternative detector, not a new
signal.

-------------------------------------------------------------------------
Construction (testing-by-betting; Shafer 2021; Waudby-Smith & Ramdas
2024; surveyed in Ramdas, Grunwald, Vovk & Shafer 2023):

1. Warmup calibration (identical convention to CalibratedEWMA): collect
   the first `warmup_steps` raw curvature_score values; compute their
   sample mean M and sample std S. UNLIKE CalibratedEWMA, this
   calibration is *fixed* after warmup -- it is not updated online. This
   is a deliberate, load-bearing design choice: an online-adapting
   baseline is exactly the mechanism that lets OTSDDetector "absorb" a
   sustained attack and stop alerting after one onset spike (see the
   seed-0 malicious-FT trace discussed in TAE2026_OTSD.tex Sec. 3 /
   TMLR_OTSD.tex Sec. 5). A fixed null cannot re-normalize around an
   ongoing attack, so it should not exhibit that failure mode -- but by
   the same token it also cannot adapt to legitimate slow drift (e.g. LR
   decay), so it is untested against exactly the confound that broke
   OTSDDetector until Sec. 4 of the e-values paper checks it directly.

   A SECOND, INDEPENDENT PROBLEM WAS FOUND AND FIXED HERE, distinct from
   the discrete-spike/adaptive-bet issue above: naively treating (M, S)
   as if they were the TRUE (unknown) null mean and standard deviation --
   i.e. plugging in point estimates and proceeding as though the null
   were simple rather than composite -- makes the whole construction
   invalid. tests/test_eprocess.py's Ville's-inequality check caught
   this directly: at warmup_steps=8 (OTSDDetector's own default), the
   empirical false-alarm rate against a pure i.i.d. Gaussian null was
   18.2% (900 synthetic runs) against a nominal alpha=5% -- not
   Monte Carlo noise, and it shrinks toward nominal as warmup grows
   (7.2% at 20 steps, 2.4% at 50, 0.6% at 100; see
   paper/EValues2026_OTSD.tex Sec. 3), confirming the mechanism: M and S
   are themselves noisy estimates from only `warmup_steps` samples, and
   ignoring that noise systematically overstates evidence. The fix
   (`calib_delta` below) replaces (M, S) with a conservative one-sided
   tolerance bound on the true (mu0, sigma0), derived from the sampling
   distributions of the mean and variance of a length-`warmup_steps`
   i.i.d. sample, so that treating the bound as the true null parameter
   is valid up to an explicit extra failure probability `calib_delta`
   (unioned with the test's own alpha -- see the docstring of
   `_conservative_null_params` for the derivation).

2. Standardize each post-warmup raw value: z_t = (raw_t - mu0) / sigma0
   (SIGNED, not absolute -- attacks are assumed to raise curvature, a
   one-sided alternative, matching every attack studied in this project).

3. Map to a bounded variable Y_t = clip((z_t + B) / (2B), 0, 1) with
   B = 5.0 (a standard "5-sigma" clip, chosen independently of but
   numerically identical to the kappa_clip used in TMLR_OTSD.tex's CUSUM
   outlier-isolation check). Under a correctly-specified null, z_t has
   conditional mean <= 0, so Y_t has conditional mean <= 0.5 = m0.

4. Betting fraction: a FIXED, equal-weight GRID MIXTURE over
   K constants lambda_1,...,lambda_K in (0, LAMBDA_MAX], set once before
   any data is seen (so each is trivially predictable), rather than one
   adaptively-estimated lambda_t. For each grid point k, maintain its own
   wealth process E_t^{(k)} = E_{t-1}^{(k)} * (1 + lambda_k*(Y_t - m0)),
   E_0^{(k)}=1, and report the average E_t = (1/K) sum_k E_t^{(k)}.

   AN EARLIER VERSION OF THIS FILE used a single ADAPTIVE lambda_t, set
   from a decayed running mean of Y_1..Y_{t-1} (an "aGRAPA-lite" rule).
   tests/test_eprocess.py caught it failing on real attack runs (0/10
   seeds beating the ad hoc detector on every attack, AUROC as low as
   0.08 -- worse than random) via
   scripts/run_eprocess_experiment.py, and a step-by-step trace
   explained why: malicious fine-tuning's parameter-injection spike is
   ONE step wide (see TAE2026_OTSD.tex / TMLR_OTSD.tex's repeated
   observation that this attack has a discrete, single-step signature).
   By definition, a PREDICTABLE lambda_t cannot react to the spike at
   the step it happens -- it can only react to it on the NEXT step, by
   which point the raw signal has typically already reverted toward
   baseline (the same "absorption" shape documented for OTSDDetector and
   GradVar). An adaptive rule that needs several steps of sustained
   elevation to ramp lambda_t up is structurally blind to single-step
   spikes. A fixed grid has no such ramp-up lag: every grid point bets
   at its full fixed size on every single step from the moment warmup
   ends, so a one-step spike is fully priced into that step's factor
   immediately. This is a real, disclosed methodological finding of this
   project, not merely a bug fix -- see paper/EValues2026_OTSD.tex Sec. 3.

5. E_t = (1/K) * sum_{k=1}^K E_t^{(k)},  E_t^{(k)} = prod_{s<=t} (1 + lambda_k*(Y_s - m0)).

-------------------------------------------------------------------------
Validity (Ville's inequality), proof sketch:
Fix any single grid point lambda_k in (0, LAMBDA_MAX]. Under the null,
E[Y_t - m0 | F_{t-1}] <= 0 for every t (one-sided null), so
    E[E_t^{(k)} | F_{t-1}] = E_{t-1}^{(k)} * (1 + lambda_k * E[Y_t-m0|F_{t-1}])
                            <= E_{t-1}^{(k)}
i.e. (E_t^{(k)}) is a nonnegative supermartingale under the null with
E_0^{(k)}=1, for every fixed lambda_k (predictability is trivial here --
lambda_k never depends on any data at all). A finite, data-independent
average of nonnegative supermartingales, each starting at 1, is itself a
nonnegative supermartingale starting at 1 (linearity of conditional
expectation): E[E_t|F_{t-1}] = (1/K) sum_k E[E_t^{(k)}|F_{t-1}]
<= (1/K) sum_k E_{t-1}^{(k)} = E_{t-1}. By Ville's inequality,
P(exists t: E_t >= 1/alpha) <= alpha, for ANY stopping rule -- including
"keep training and checking forever," the anytime-monitoring use case
this project cares about. This holds regardless of how the grid is
chosen (grid choice affects power, never validity);
tests/test_eprocess.py checks it empirically against a synthetic null,
independent of the ML training pipeline, before this class is ever
pointed at real training runs.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


def default_grid(lambda_max: float = 1.99, k: int = 7) -> Tuple[float, ...]:
    """Evenly spaced fixed bets in (0, lambda_max], predictable trivially
    since they are chosen before any data is seen."""
    return tuple(lambda_max * (i + 1) / k for i in range(k))


def _conservative_null_params(warmup_values: List[float], delta: float,
                               min_std: float) -> Tuple[float, float]:
    """
    Replace the warmup sample's (mean M, std S) with a one-sided
    tolerance bound on the TRUE (unknown) null (mu0, sigma0), so that
    treating the returned values as if they were exactly (mu0, sigma0)
    is valid up to an extra failure probability of at most `delta`.

    Standard Gaussian-sample tolerance-bound derivation (e.g. any
    mathematical-statistics text's treatment of one-sided confidence
    bounds for a normal mean/variance): for n i.i.d. N(mu0, sigma0^2)
    draws with sample mean M and sample std S,
        (n-1) S^2 / sigma0^2 ~ chi-squared(n-1)
        (M - mu0) / (S / sqrt(n)) ~ Student-t(n-1)
    A false alarm here means our operating null understates how far
    raw_t sits above the true baseline -- i.e. mu0_op too LOW or
    sigma0_op too SMALL. So we want an UPPER (1 - delta/2) confidence
    bound on each (splitting the delta budget so the union of the two
    "bound fails" events has probability <= delta):
        sigma0_op = S * sqrt((n-1) / chi2.ppf(delta/2, n-1))
        mu0_op    = M + t.ppf(1 - delta/2, n-1) * S / sqrt(n)
    Both push the operating null in the conservative (harder-to-trigger)
    direction. This is checked directly by
    tests/test_eprocess.py::test_ville_inequality_holds_on_synthetic_null,
    which failed (18.2% vs. nominal 5%) before this correction was added
    and passes with a comfortable margin after it.
    """
    from scipy.stats import t as t_dist, chi2 as chi2_dist
    n = len(warmup_values)
    m = sum(warmup_values) / n
    var = sum((v - m) ** 2 for v in warmup_values) / (n - 1) if n > 1 else 0.0
    s = max(var, min_std ** 2) ** 0.5
    if n <= 1:
        return m, s  # cannot form a tolerance bound from a single sample
    q_lo = chi2_dist.ppf(delta / 2, df=n - 1)
    sigma_op = s * ((n - 1) / max(q_lo, 1e-12)) ** 0.5
    t_hi = t_dist.ppf(1 - delta / 2, df=n - 1)
    mu_op = m + t_hi * s / (n ** 0.5)
    return mu_op, max(sigma_op, min_std)


@dataclass
class EProcessConfig:
    warmup_steps: int = 8
    B: float = 5.0            # signed z-score clip bound ("5-sigma")
    lambda_max: float = 1.99  # keeps 1 + lambda*(Y-0.5) > 0 for Y in [0,1]
    grid_size: int = 7        # number of fixed bets in the mixture grid
    calib_delta: float = 0.10  # extra failure-probability budget for the
                                # warmup-sample tolerance bound on (mu0,
                                # sigma0); union with the test's own alpha
                                # gives the TOTAL false-alarm probability.
                                # See _conservative_null_params above.
    eps: float = 1e-8
    min_std: float = 1e-6


@dataclass
class EProcessState:
    step: int
    raw_score: float
    y: float                  # bounded transform of the signed z-score
    e_value: float            # E_t = mean over the grid's wealth processes
    log_e: float               # log E_t, used as the AUROC ranking score
    in_warmup: bool


class BettingEProcessDetector:
    """
    Usage::

        det = BettingEProcessDetector(EProcessConfig(warmup_steps=8))
        for step, raw in enumerate(curvature_score_stream):
            state = det.update(step, raw)
            if state.e_value >= 1.0 / alpha:
                ...  # anytime-valid alert at level alpha

    `raw` should be the same per-step statistic OTSDDetector/CalibratedEWMA
    consume (e.g. CurvatureStats.curvature_score) -- this class is a
    drop-in alternative DETECTOR over the same SIGNAL, not a new signal.

    Internally runs a fixed-grid mixture of constant-bet wealth processes
    (see module docstring for why this replaced an earlier adaptive-bet
    design) and reports their average as E_t.
    """

    def __init__(self, config: EProcessConfig | None = None):
        self.cfg = config or EProcessConfig()
        self._grid = default_grid(self.cfg.lambda_max, self.cfg.grid_size)
        self._warmup_buf: List[float] = []
        self._mu0: Optional[float] = None
        self._sigma0: Optional[float] = None
        self._n = 0
        self._e_grid = [1.0 for _ in self._grid]  # E_t^{(k)}, one per grid point
        self._history: List[EProcessState] = []

    def update(self, step: int, raw: float) -> EProcessState:
        raw = float(raw)
        cfg = self.cfg

        if self._n < cfg.warmup_steps:
            self._warmup_buf.append(raw)
            self._n += 1
            if self._n == cfg.warmup_steps:
                self._mu0, self._sigma0 = _conservative_null_params(
                    self._warmup_buf, cfg.calib_delta, cfg.min_std)
            state = EProcessState(step=step, raw_score=raw, y=0.5,
                                   e_value=1.0, log_e=0.0, in_warmup=True)
            self._history.append(state)
            return state

        # --- observe Y_t, update every grid point's martingale ---
        z = (raw - self._mu0) / (self._sigma0 + cfg.eps)
        y = min(max((z + cfg.B) / (2.0 * cfg.B), 0.0), 1.0)
        for i, lam in enumerate(self._grid):
            self._e_grid[i] = max(0.0, self._e_grid[i] * (1.0 + lam * (y - 0.5)))
        e = sum(self._e_grid) / len(self._e_grid)

        log_e = math.log(e) if e > 0 else float('-inf')
        state = EProcessState(step=step, raw_score=raw, y=y,
                               e_value=e, log_e=log_e, in_warmup=False)
        self._history.append(state)
        return state

    # ------------------------------------------------------------------
    def compute_auroc(self, attack_start_step: int, total_steps: int) -> float:
        from sklearn.metrics import roc_auc_score
        post = [s for s in self._history if not s.in_warmup]
        if len(post) < 2:
            return float('nan')
        scores = [s.log_e for s in post]
        labels = [1 if s.step >= attack_start_step else 0 for s in post]
        if len(set(labels)) < 2:
            return float('nan')
        try:
            return float(roc_auc_score(labels, scores))
        except Exception:
            return float('nan')

    def first_crossing(self, alpha: float) -> Optional[int]:
        """First step at which E_t >= 1/alpha (an anytime-valid alert at
        level alpha), or None if it never crosses in this run."""
        thresh = 1.0 / alpha
        for s in self._history:
            if not s.in_warmup and s.e_value >= thresh:
                return s.step
        return None

    def max_e_value(self) -> float:
        vals = [s.e_value for s in self._history if not s.in_warmup]
        return max(vals) if vals else float('nan')

    def get_history(self) -> List[EProcessState]:
        return list(self._history)

    def reset(self) -> None:
        self.__init__(self.cfg)


@dataclass
class RestartConfig:
    window: int = 30          # steps per window, including that window's own warmup
    warmup_steps: int = 8     # warmup steps at the START of each window (recalibrates locally)
    n_windows: int = 5        # total pre-declared windows; alpha is split n_windows-ways
    B: float = 5.0
    lambda_max: float = 1.99
    grid_size: int = 7
    calib_delta: float = 0.10


class RestartingEProcessDetector:
    """
    Fixes the long-horizon false-alarm blowup documented in
    paper/EValues2026_OTSD.tex Sec. 6 (BettingEProcessDetector's fixed,
    never-updated null lets ordinary long-run curvature drift saturate
    the bounded transform and compound geometrically, false-alarming in
    7-8/10 benign seeds at a 150-step horizon). Root cause: ONE null,
    calibrated ONCE, is asked to remain valid arbitrarily far into a
    training run whose statistics are not actually stationary that far
    out.

    Fix: partition the run into `n_windows` PRE-DECLARED, fixed-length
    windows of `window` steps each (window boundaries do not depend on
    the data). Run an independent BettingEProcessDetector inside each
    window, recalibrating its own local null from that window's first
    `warmup_steps` observations -- so no single null is ever asked to
    stay valid for longer than `window` steps, however long the overall
    run is. Because each window's calibration only has to describe THAT
    window's local statistics, ordinary drift across DIFFERENT windows
    can no longer compound into one runaway process the way it did with
    a single global null (validated empirically below, and in
    paper/EValues2026_OTSD.tex Sec. 7).

    Validity (union bound, in place of the single-process Ville's
    inequality argument): each window's e-process, run alone, is valid
    at its own level alpha_r = alpha / n_windows (same proof as
    BettingEProcessDetector, applied independently within each window).
    An "ensemble alert" fires if ANY window's process crosses
    1/alpha_r = n_windows/alpha. By the union bound over n_windows
    independent events each with probability <= alpha/n_windows under
    the null,
        P(any window alarms) <= sum_r P(window r alarms) <= n_windows * (alpha/n_windows) = alpha.
    This holds regardless of any dependence between windows (union
    bound needs no independence assumption), and regardless of how
    `n_windows` or `window` are chosen -- both are power/coverage
    tradeoffs, not validity assumptions, exactly as the grid choice was
    for the single-window detector.

    `n_windows` must be fixed in advance (it determines the alpha split
    and the union bound): choosing it after seeing data, or from data,
    would break validity, just as choosing lambda_t adaptively from
    Y_t itself would.
    """

    def __init__(self, config: RestartConfig | None = None):
        self.cfg = config or RestartConfig()
        self._windows: List[BettingEProcessDetector] = []
        self._history: List[EProcessState] = []

    def _window_index(self, step: int) -> int:
        return step // self.cfg.window

    def update(self, step: int, raw: float) -> EProcessState:
        cfg = self.cfg
        w = self._window_index(step)
        while len(self._windows) <= w:
            sub_cfg = EProcessConfig(warmup_steps=cfg.warmup_steps, B=cfg.B,
                                      lambda_max=cfg.lambda_max, grid_size=cfg.grid_size,
                                      calib_delta=cfg.calib_delta)
            self._windows.append(BettingEProcessDetector(sub_cfg))
        local_step = step - w * cfg.window
        sub_state = self._windows[w].update(local_step, raw)

        # Ensemble score: running max log-e-value across all windows opened
        # so far (causal -- only uses windows that have already started).
        max_log_e = max((win.max_e_value() for win in self._windows[:w + 1]
                          if not math.isnan(win.max_e_value())), default=1.0)
        max_log_e = math.log(max_log_e) if max_log_e > 0 else float('-inf')

        state = EProcessState(step=step, raw_score=raw, y=sub_state.y,
                               e_value=sub_state.e_value, log_e=max_log_e,
                               in_warmup=sub_state.in_warmup)
        self._history.append(state)
        return state

    def ensemble_alert(self, alpha: float) -> Optional[int]:
        """First step at which ANY window's process crosses its
        Bonferroni-split threshold n_windows/alpha -- the ensemble's
        anytime-valid alert at overall level alpha (see class docstring
        for the union-bound argument)."""
        thresh = self.cfg.n_windows / alpha
        for w_idx, win in enumerate(self._windows):
            for s in win.get_history():
                if not s.in_warmup and s.e_value >= thresh:
                    return w_idx * self.cfg.window + s.step
        return None

    def compute_auroc(self, attack_start_step: int, total_steps: int) -> float:
        from sklearn.metrics import roc_auc_score
        post = [s for s in self._history if not s.in_warmup]
        if len(post) < 2:
            return float('nan')
        scores = [s.log_e for s in post]
        labels = [1 if s.step >= attack_start_step else 0 for s in post]
        if len(set(labels)) < 2:
            return float('nan')
        try:
            return float(roc_auc_score(labels, scores))
        except Exception:
            return float('nan')

    def get_history(self) -> List[EProcessState]:
        return list(self._history)


@dataclass
class MultiScaleConfig:
    # (window, warmup_steps) pairs, one RestartingEProcessDetector per
    # scale. Chosen before any data is seen (predictable, like every
    # other design choice in this file).
    scales: Tuple[Tuple[int, int], ...] = ((15, 5), (30, 8), (60, 10))
    total_steps: int = 150   # used only to compute n_windows per scale
    B: float = 5.0
    lambda_max: float = 1.99
    grid_size: int = 7
    calib_delta: float = 0.10


class MultiScaleRestartDetector:
    """
    Answers a question Section 7's single-window-size restart-mixture
    left open (paper/EValues2026_OTSD.tex Limitation 4/5): does
    committing to ONE window size cost something relative to a
    construction that does not have to commit at all?

    Built entirely from already-proven, already-tested pieces -- no new
    supermartingale derivation, deliberately, given the two prior
    constructions in this file (the adaptive bet, the naive plug-in
    calibration) each had a real bug caught only by dedicated testing.
    This class is "just" a union bound applied one level higher than
    RestartingEProcessDetector's: run several RestartingEProcessDetector
    instances in parallel, one per (window, warmup) scale in
    `cfg.scales`, and alert if ANY window at ANY scale crosses its own
    Bonferroni-split threshold.

    Validity: each scale's windows are already individually valid at
    level alpha/N_s where N_s is that scale's window count (this is
    exactly RestartingEProcessDetector's own proof). Pooling ALL scales'
    windows into one flat list of `sum(N_s)` events and Bonferroni-splitting
    alpha across THAT total count is the same union-bound argument
    applied to a bigger (but still finite, still pre-declared) collection
    of events:
        P(any window at any scale alarms)
            <= sum_s sum_{r in scale s} P(window r alarms)
            <= sum_s N_s * (alpha / sum_s N_s) = alpha.
    No new proof technique; the same one, one level up. This is exactly
    what "built from pieces already proven correct" means in practice.
    """

    def __init__(self, config: MultiScaleConfig | None = None):
        self.cfg = config or MultiScaleConfig()
        self._detectors: List[RestartingEProcessDetector] = []
        self._n_windows_per_scale: List[int] = []
        for window, warmup in self.cfg.scales:
            n_windows = max(1, -(-self.cfg.total_steps // window))  # ceil div
            self._n_windows_per_scale.append(n_windows)
            rc = RestartConfig(window=window, warmup_steps=warmup, n_windows=n_windows,
                                B=self.cfg.B, lambda_max=self.cfg.lambda_max,
                                grid_size=self.cfg.grid_size, calib_delta=self.cfg.calib_delta)
            self._detectors.append(RestartingEProcessDetector(rc))
        self._total_windows = sum(self._n_windows_per_scale)

    def update(self, step: int, raw: float) -> List[EProcessState]:
        """Feeds `raw` to every scale; returns each scale's per-step state
        (mirrors each scale's own RestartingEProcessDetector.update)."""
        return [det.update(step, raw) for det in self._detectors]

    def ensemble_alert(self, alpha: float) -> Optional[int]:
        """First step at which ANY window at ANY scale crosses the
        pooled Bonferroni threshold total_windows/alpha."""
        alpha_pooled = alpha / self._total_windows
        thresh = 1.0 / alpha_pooled
        earliest = None
        for det in self._detectors:
            for w_idx, win in enumerate(det._windows):
                for s in win.get_history():
                    if not s.in_warmup and s.e_value >= thresh:
                        step = w_idx * det.cfg.window + s.step
                        if earliest is None or step < earliest:
                            earliest = step
        return earliest

    def compute_auroc(self, attack_start_step: int, total_steps: int) -> float:
        """Ensemble AUROC score at each step = max log-e-value across all
        scales' running maxima so far (causal)."""
        from sklearn.metrics import roc_auc_score
        per_scale_hist = [det.get_history() for det in self._detectors]
        n = min(len(h) for h in per_scale_hist)
        scores, labels = [], []
        for t in range(n):
            states = [h[t] for h in per_scale_hist]
            if states[0].in_warmup:
                continue
            scores.append(max(s.log_e for s in states))
            labels.append(1 if t >= attack_start_step else 0)
        if len(set(labels)) < 2 or not scores:
            return float('nan')
        try:
            return float(roc_auc_score(labels, scores))
        except Exception:
            return float('nan')


@dataclass
class DriftConfig:
    warmup_steps: int = 8
    B: float = 5.0
    lambda_max: float = 1.99
    grid_size: int = 7
    calib_delta: float = 0.10
    drift_coefficient: float = 0.02
    eps: float = 1e-8
    min_std: float = 1e-6
    # The operating null mean at post-warmup local step tau is
    #   mu_0,tau = mu_0,op + drift_coefficient * sigma_0,op * tau
    # i.e. an allowance of `drift_coefficient` standard deviations of
    # upward drift per step, chosen ONCE from warmup-only data (same
    # information already used for mu_0,op/sigma_0,op -- no new
    # data-dependence is introduced) and applied as a KNOWN,
    # DETERMINISTIC function of tau from then on.


class DriftTolerantEProcessDetector:
    """
    A direct, minimal-new-machinery attempt at the "genuinely time-uniform
    tolerance for a DRIFTING null" construction named as future work in
    paper/EValues2026_OTSD.tex's Discussion section, after three other
    mitigations (clip-width sweep, single-scale restart-mixture,
    multi-scale pooling -- Appendices D, B, G) each failed to remove the
    validity-power tension rather than relocate it.

    Design principle: do NOT try to adaptively estimate the drift (that
    reintroduces the ad hoc detector's own absorption failure -- a
    data-dependent null that updates from recent observations cannot
    distinguish "benign drift" from "the attack itself", which is
    exactly why RestartingEProcessDetector recalibrates only at
    PRE-DECLARED boundaries, never continuously). Instead, relax the
    null hypothesis itself to a PRE-SPECIFIED, deterministic drift
    ALLOWANCE: rather than testing "the conditional mean does not
    exceed mu_0" (BettingEProcessDetector's null), test "the conditional
    mean does not exceed mu_0 plus a known, disclosed drift rate per
    step". Because the allowance is a fixed function of elapsed
    post-warmup steps -- not of any observed post-warmup data -- the
    validity proof is IDENTICAL to BettingEProcessDetector's
    (Appendix~A): the construction never required the null mean to be
    CONSTANT, only PREDICTABLE, and a known deterministic function of
    step count is trivially predictable. No new proof technique.

    This is deliberately the simplest possible instance of "time-uniform
    tolerance for drift" -- a single global linear rate, not a
    confidence-sequence-style widening boundary
    (Howard et al. 2021) or a full changepoint mixture. It is offered
    as a real, validated data point on that spectrum, not a claim to
    have implemented the general construction.
    """

    def __init__(self, config: DriftConfig | None = None):
        self.cfg = config or DriftConfig()
        self._grid = default_grid(self.cfg.lambda_max, self.cfg.grid_size)
        self._warmup_buf: List[float] = []
        self._mu0: Optional[float] = None
        self._sigma0: Optional[float] = None
        self._n = 0
        self._tau = 0  # post-warmup step counter
        self._e_grid = [1.0 for _ in self._grid]
        self._history: List[EProcessState] = []

    def update(self, step: int, raw: float) -> EProcessState:
        raw = float(raw)
        cfg = self.cfg

        if self._n < cfg.warmup_steps:
            self._warmup_buf.append(raw)
            self._n += 1
            if self._n == cfg.warmup_steps:
                self._mu0, self._sigma0 = _conservative_null_params(
                    self._warmup_buf, cfg.calib_delta, cfg.min_std)
            state = EProcessState(step=step, raw_score=raw, y=0.5,
                                   e_value=1.0, log_e=0.0, in_warmup=True)
            self._history.append(state)
            return state

        mu_tau = self._mu0 + cfg.drift_coefficient * self._sigma0 * self._tau
        self._tau += 1
        z = (raw - mu_tau) / (self._sigma0 + cfg.eps)
        y = min(max((z + cfg.B) / (2.0 * cfg.B), 0.0), 1.0)
        for i, lam in enumerate(self._grid):
            self._e_grid[i] = max(0.0, self._e_grid[i] * (1.0 + lam * (y - 0.5)))
        e = sum(self._e_grid) / len(self._e_grid)

        log_e = math.log(e) if e > 0 else float('-inf')
        state = EProcessState(step=step, raw_score=raw, y=y,
                               e_value=e, log_e=log_e, in_warmup=False)
        self._history.append(state)
        return state

    def compute_auroc(self, attack_start_step: int, total_steps: int) -> float:
        from sklearn.metrics import roc_auc_score
        post = [s for s in self._history if not s.in_warmup]
        if len(post) < 2:
            return float('nan')
        scores = [s.log_e for s in post]
        labels = [1 if s.step >= attack_start_step else 0 for s in post]
        if len(set(labels)) < 2:
            return float('nan')
        try:
            return float(roc_auc_score(labels, scores))
        except Exception:
            return float('nan')

    def first_crossing(self, alpha: float) -> Optional[int]:
        thresh = 1.0 / alpha
        for s in self._history:
            if not s.in_warmup and s.e_value >= thresh:
                return s.step
        return None

    def get_history(self) -> List[EProcessState]:
        return list(self._history)


@dataclass
class NormalMixtureConfig:
    warmup_steps: int = 8
    B: float = 5.0             # same signed z-score clip as BettingEProcessDetector
    lambda_max: float = 1.99
    n_quad: int = 41           # quadrature points approximating the continuous prior
    rho2: float = 1.0          # half-normal prior "spread" over the betting
                                # fraction lambda in (0, lambda_max] -- fixed,
                                # pre-declared, not fit to data.
    drift_coefficient: float = 0.0
    calib_delta: float = 0.10
    eps: float = 1e-8
    min_std: float = 1e-6


class NormalMixtureEProcessDetector:
    """
    A first attempt at this construction used a closed-form normal-mixture
    martingale on the RAW (unbounded) standardized score -- the textbook
    Howard et al. (2021) "method of mixtures" boundary, re-derived directly
    (not transcribed) via completing the square:
        M_t = exp( rho2*S_t^2 / (2*(1+rho2*t)) ) / sqrt(1+rho2*t).
    It FAILED its own synthetic-null Ville's-inequality check (empirical
    FPR 96.8% vs. nominal alpha=5%, 500 runs) and was abandoned rather than
    forced through. Mechanism, traced directly: with only `warmup_steps=8`
    calibration samples, the tolerance-bound sigma0 (Appendix A) is itself
    noisy, and on the unlucky runs where it comes out small, dividing by it
    produces an occasional, unbounded-magnitude standardized score -- with
    no clip anywhere in that construction, a SINGLE such step can blow the
    martingale past any threshold on purely benign data. The fixed-grid
    constructions elsewhere in this file never hit this failure mode
    because they clip the standardized score to a bounded Y_t in [0,1]
    BEFORE betting on it; the closed-form attempt's appeal (an unbounded
    exponential-family sum has a clean Gaussian-integral closed form) is
    exactly what removed that protection. Documented here rather than
    silently deleted, in the same spirit as Appendix C's adaptive-bet
    failure.

    This class is the corrected replacement, built the safe way: a FINE
    (`n_quad`, default 41, vs. the 7-point grid used elsewhere), NON-
    UNIFORMLY WEIGHTED quadrature grid over the betting fraction lambda in
    (0, lambda_max], applied to the SAME already-validated bounded Y_t in
    [0,1] (identical clip-and-transform as BettingEProcessDetector /
    DriftTolerantEProcessDetector). Weights w_k are a half-normal(0,rho2)
    density evaluated at each lambda_k and renormalized to sum to 1 --
    a discretized numerical approximation to a continuous half-normal
    prior over the betting fraction (the natural one-sided analogue of
    Howard et al.'s normal-mixture boundary for this one-sided testing
    problem), rather than the elsewhere-used uniform 7-point average.

    VALIDITY carries NO new proof risk: each E_t^(k) = prod_{i<=t}
    (1 + lambda_k*(Y_i - 0.5)) is individually a valid nonnegative
    martingale under H0 (E[Y_i|past] <= 0.5), by the exact argument
    already used and tested for BettingEProcessDetector. A weighted
    average sum_k w_k * E_t^(k), with FIXED weights w_k >= 0 summing to 1
    (not fit to data), is itself a valid nonnegative martingale -- the
    same "convex combination of martingales is a martingale" fact already
    relied on for the elsewhere-uniform-weight grid, here just applied
    with n_quad=41 non-uniform weights instead of 7 uniform ones. Ville's
    inequality applies identically: P(exists t: E_t >= 1/alpha) <= alpha.

    LIMITS OF THIS CLAIM, stated plainly: this is a genuinely finer and
    differently-weighted approximation to a continuous mixture, checked
    (like everything else here) on a synthetic null before real data --
    but it is still, underneath, a discretized grid average, not a closed-
    form continuous integral; the closed-form route was the one that would
    have closed that gap fully, and it is the one that failed. Whether the
    finer/reweighted grid improves the empirical validity-power tradeoff
    over the existing 7-point uniform grid is an empirical question,
    checked on the same synthetic null and the same real long-horizon
    confound ablation as every other construction here -- see
    tests/test_eprocess.py and scripts/run_normalmixture_confound.py, and
    paper/EValues2026_OTSD.tex Appendix I for the result exactly as found.
    """

    def __init__(self, config: NormalMixtureConfig | None = None):
        self.cfg = config or NormalMixtureConfig()
        cfg = self.cfg
        lambdas = [cfg.lambda_max * (k + 0.5) / cfg.n_quad for k in range(cfg.n_quad)]
        raw_w = [math.exp(-(lam * lam) / (2.0 * cfg.rho2)) for lam in lambdas]
        total_w = sum(raw_w)
        self._lambdas = lambdas
        self._weights = [w / total_w for w in raw_w]
        self._warmup_buf: List[float] = []
        self._mu0: Optional[float] = None
        self._sigma0: Optional[float] = None
        self._n = 0
        self._tau = 0
        self._e_grid = [1.0 for _ in lambdas]
        self._history: List[EProcessState] = []

    def update(self, step: int, raw: float) -> EProcessState:
        raw = float(raw)
        cfg = self.cfg

        if self._n < cfg.warmup_steps:
            self._warmup_buf.append(raw)
            self._n += 1
            if self._n == cfg.warmup_steps:
                self._mu0, self._sigma0 = _conservative_null_params(
                    self._warmup_buf, cfg.calib_delta, cfg.min_std)
            state = EProcessState(step=step, raw_score=raw, y=0.5,
                                   e_value=1.0, log_e=0.0, in_warmup=True)
            self._history.append(state)
            return state

        self._tau += 1
        mu_tau = self._mu0 + cfg.drift_coefficient * self._sigma0 * self._tau
        z = (raw - mu_tau) / (self._sigma0 + cfg.eps)
        y = min(max((z + cfg.B) / (2.0 * cfg.B), 0.0), 1.0)
        for i, lam in enumerate(self._lambdas):
            self._e_grid[i] = max(0.0, self._e_grid[i] * (1.0 + lam * (y - 0.5)))
        e = sum(w * ev for w, ev in zip(self._weights, self._e_grid))

        log_e = math.log(e) if e > 0 else float('-inf')
        state = EProcessState(step=step, raw_score=raw, y=y,
                               e_value=e, log_e=log_e, in_warmup=False)
        self._history.append(state)
        return state

    def compute_auroc(self, attack_start_step: int, total_steps: int) -> float:
        from sklearn.metrics import roc_auc_score
        post = [s for s in self._history if not s.in_warmup]
        if len(post) < 2:
            return float('nan')
        scores = [s.log_e for s in post]
        labels = [1 if s.step >= attack_start_step else 0 for s in post]
        if len(set(labels)) < 2:
            return float('nan')
        try:
            return float(roc_auc_score(labels, scores))
        except Exception:
            return float('nan')

    def first_crossing(self, alpha: float) -> Optional[int]:
        thresh = 1.0 / alpha
        for s in self._history:
            if not s.in_warmup and s.e_value >= thresh:
                return s.step
        return None

    def get_history(self) -> List[EProcessState]:
        return list(self._history)
