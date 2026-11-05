# Frozen design (declared 2026-09-30T11:36:39+05:30) -- BEFORE opening streams/test_cnn.npz and streams/test_tf.npz

Selected on dev seeds 0-9 only (results/dev_grid.json, results/dev_grid2.json; 36 configs).
Common betting params: B=3.0, rho2=10, K=41, lambda_max=1.99, transform=log, sides=two.
Rule A (conservative): maximize dev detection subject to dev benign-FA <= 0.10  -> fit_window=20, gap=0
Rule B (sensitive):    maximize dev (detection - benign FA)                      -> fit_window=40, gap=0
Thresholds: SR e-detector T/alpha = 300/0.05 = 6000; cumulative e-process 1/alpha = 20.
Test data (never used for any choice): small_cnn seeds 1000-1029 (30), tiny_transformer seeds 2000-2014 (15).

## Amendment 1 (2026-09-30T13:04:32+05:30) -- POST-HOC, labelled exploratory
Held-out TF test (seeds 2000-2014) showed the frozen design fails validity on tiny_transformer
(forecast_cum benign FA 54/60), diagnosed as local-linear forecast bias at the inflection of a smooth,
nearly noise-free curvature curve. Test sets streams/test_cnn.npz and streams/test_tf.npz are now
CONSUMED for design purposes. Any revised design is tuned on dev CNN (0-9) + fresh TF dev (3000-3004)
and confirmed only on FRESH seeds: TF 4000-4014, CNN 5000-5014. The frozen-design results above stay
reported as-is.

## Amendment 2 (2026-09-30T13:06:37+05:30) -- revised-design selection rule, declared BEFORE the sweep
Sweep: poly in {1,2} x incr_floor in {0,1,2} x fit_window in {20,30,40}, gap=0, B=3, rho2=10,
detector = forecast_sr (SR e-detector, threshold T/alpha). Data: CNN dev (seeds 0-9) and TF dev (3000-3004).
Rule: among configs whose benign false-alarm rate is <= 0.10 on BOTH dev sets separately, pick the one
maximizing mean post-onset detection rate pooled over both dev sets. Ties -> smaller fit_window.
If no config satisfies the constraint, report that and pick the minimum-FA config.

## Amendment 3 (2026-09-30T13:24:02+05:30) -- FINAL design + final protocol, declared BEFORE touching fresh seeds
Amendment-2 rule result (results/dev_grid3.json): the only configs with benign FA <= 0.10 on both dev sets are
poly=2, incr_floor in {1,2}, fit_window=20 (both have 0 detection at the model-based threshold). Tie rule
-> smaller incr_floor: FINAL = poly=2, incr_floor=1.0, fit_window=20, gap=0, B=3, rho2=10, log, two-sided.
Ablation comparator 'lin' = original frozen design (poly=1, incr_floor=0, fit_window=20).
Final protocol:
  (a) model-based threshold (SR: T/alpha=6000; cumulative: 1/alpha=20) evaluated on FRESH seeds
      (CNN 5000-5014, TF 4000-4014);
  (b) split-conformal run-level threshold: q = ceil((m+1)(1-alpha))-th smallest whole-run max statistic over
      m benign calibration runs (CNN: benign runs of streams/test_cnn.npz, m=120; TF: streams/test_tf.npz,
      m=60), evaluated on the same FRESH seeds; same calibration applied to every baseline's score.
  (c) pooled run-level AUROC with bootstrap CI on FRESH seeds.
Nothing about the design may change after this point.

## Amendment 4 (2026-09-30T13:27:16+05:30) -- real-data runs (no tuning; final design only)
MNIST/small_cnn seeds 6000-6019 (first 10 = conformal calibration, last 10 = evaluation), then
CIFAR-10/ResNet-18 seeds 7000-7004 (model-based thresholds only; too few benign runs to calibrate).
Conditions: const, cosine, clipon (benign); lp, gi, mft and *_cos (attacks). No curriculum on real data.

## Amendment 5 (2026-09-30T13:41:46+05:30) -- baseline bug fix + one bounded power experiment (gap), rule declared BEFORE running
(1) BUG FIX: the fixed-null baseline used the upper tolerance bound for BOTH sides of the two-sided test; on stationary
    Gaussian data it false-alarmed 75-79%. Fixed: lower side now centres on the mirrored lower bound. After the fix, on
    stationary Gaussian data fixed_cum/fixed_sr alarm 2.7%/2.0% (150 runs). All 'fixed_*' numbers computed before this
    fix are superseded; forecast-mode numbers are unaffected (z_dn = -z_up, as before).
(2) Gap experiment: final forecaster (poly=2, incr_floor=1, fit_window=20, B=3, rho2=10), gap in {0,5,10,20,30}.
    Data: CNN dev (0-9), TF dev (3000-3004), synthetic null families (60 runs each), synthetic 5-sigma shift (power).
    Rule: among gaps with benign FA <= 0.10 on CNN dev, on TF dev, and <= 0.10 on EVERY synthetic null family,
    pick the gap maximizing the mean of (CNN-dev detection, TF-dev detection, synthetic-shift power) for forecast_sr.
    If the best admissible gap does not beat gap 0 by >= 0.10 absolute mean power, keep gap 0.
    A newly chosen gap would be confirmed on FRESH seeds CNN 8000-8014, TF 9000-9014 (not yet collected).

## Amendment 6 (2026-09-30T13:51:57+05:30) -- gap experiment result + one bounded power experiment (sub-Gaussian evidence), rule declared BEFORE running
(1) Gap experiment (results/dev_grid4.json): every gap > 0 breaks validity (synthetic-null max FA 0.63-1.00; TF dev FA 0.25-0.70)
    and gives 0 power on the synthetic 5-sigma shift. Rule -> gap = 0 retained.
(2) Structural observation: the bounded bet multiplies wealth by < 2 per step (far less after half-normal weighting), so a threshold of
    T/alpha = 6000 requires >= ~13-20 consecutive saturated steps; no short strong deviation can ever cross it.
(3) Experiment: alternative evidence 'subgauss': per-step log-factor lambda_k*z - lambda_k^2/2, lambda_k = sg_lmax*k/K (K=41, half-normal
    weights rho2=10), z clipped to +-B. Valid if the standardized residual is conditionally sub-Gaussian(1). Forecaster = FINAL (poly 2,
    incr_floor 1, fit 20, gap 0). Sweep: sg_lmax in {0.5,1.0,2.0} x B in {4,6}; detector forecast_sr (threshold T/alpha).
    Dev sets: CNN dev (0-9), TF dev (3000-3004), MNIST calibration half (6000-6009, benign = const/cosine/clipon), synthetic families (60 runs).
    ADMISSIBLE iff benign FA <= 0.10 on EACH of the three training dev sets and <= 0.10 on EVERY synthetic null family.
    Among admissible configs pick max mean(CNN-dev det, TF-dev det, MNIST-cal det, synthetic 5-sigma-shift power).
    If none admissible or best mean power < 0.10, keep the bounded design and report the negative result.
    Confirmation, if adopted: FRESH CNN 8000-8014, TF 9000-9014 (collected now, untouched), MNIST eval half (6010-6019), CIFAR (7000-7004).

## Amendment 6b (2026-09-30T13:52:58+05:30) -- sweep dimension added BEFORE running the sweep
Sanity check on one synthetic 5-sigma shift showed subgauss+SR peaks below ln(T/alpha) (Markov-slack threshold 6000), so the sweep
adds evidence in {sr (thr 6000), cumulative (thr 20)}: 3 sg_lmax x 2 B x 2 evidence = 12 configs. Admissibility and selection rule unchanged.

## Amendment 6c (2026-09-30T14:16:30+05:30) -- RESULT of the sub-Gaussian experiment (results/dev_grid5.json)
No SR config admissible (TF dev FA 0.25-1.00, synthetic-null FA up to 0.27). Admissible cumulative configs
(lmax 0.5/B4, 0.5/B6, 1.0/B4) have mean power 0.008, 0.000, 0.000 -- far below the 0.10 bar.
Per the declared rule: KEEP the bounded design (Amendment 3 FINAL). The power-search is closed; nothing further will be tuned.
Fresh sets collected for that experiment (CNN 8000-8014, TF 9000-9014) were never touched by any selection -> used as additional
final-evaluation seeds for the FINAL design. Final reruns use the corrected fixed-null baseline (Amendment 5).

## Amendment 7 (2026-09-30T16:03:08+05:30) -- more real-data seeds (no design change)
Reviewer feedback: real-data evidence is small. Added MNIST seeds 6020-6039 (evaluation only; calibration stays 6000-6009, so MNIST
evaluation becomes seeds 6010-6039). Final design unchanged; results reported whatever they are.

## Amendment 8 (2026-09-30T18:34:39+05:30) -- added baselines and a diagnostic, declared before running (no design change)
Reviewer-style feedback asked for (a) SPC residual-chart baselines and (b) an explicit unbiasedness test. Added, with textbook
native limits fixed in advance and NOT tuned: EWMA (lambda 0.2, L=3), CUSUM (k=0.5, h=5), Page-Hinkley (delta 0.005, threshold 50),
each on (i) the innovation detector's own standardized forecast residual and (ii) the warmup-standardized log-score (raw).
Unbiasedness diagnostic: per benign run, mean of the clipped standardized residual (should be ~0). Final-design detectors untouched.
ADWIN and BOCPD were NOT implemented (scope/time) and are listed as a limitation. Evaluation sets are the same held-out sets.

## Amendment 9 (2026-09-30T18:53:05+05:30) -- positive-power attempt with multi-channel signals; ALL rules declared BEFORE collecting any data
Motivation: the curvature score alone is weakly informative. New per-step channels (all positive, log-transformed):
  curv (curvature_score), loss (training loss on the labels the optimizer sees), gnorm (L2 norm of the gradient actually applied),
  vnorm (parameter-velocity norm), smooth, div (the monitor's own components).
Fresh seeds (never used before): dev CNN 100-109, dev TF 130-134; calibration CNN 11000-11029, TF 14000-14019, MNIST 16000-16009;
evaluation CNN 12000-12029, TF 15000-15029, MNIST 16010-16039 (real data, no curriculum condition).
Menu (fixed now): per-channel innovation residual z (quadratic forecaster, window 20, floor 1, as FINAL) and statistics
  {ewma, cusum, sr, maxz} x channels {curv, loss, gnorm, vnorm, smooth, div}, plus fusions over all channels {sum, max} of each statistic.
  'sr' = bounded SR e-detector log-statistic as in FINAL; ewma/cusum = SPC charts (lambda .2; k .5); maxz = max |z|.
Selection rule: ONE configuration for both architectures = argmax over the menu of the mean of (CNN-dev, TF-dev) pooled run-level AUROC
  (attacked runs vs benign runs, post-onset max statistic). Ties -> simpler (fewer channels). Selected on dev seeds only, then frozen.
Evaluation: run-level split-conformal threshold from the benign calibration runs at alpha=0.05 (whole-run max), applied to the held-out evaluation seeds;
  report benign false alarms, detections per attack, AUROC with CIs, seed-level check, detection latency distribution.
SUCCESS CRITERION (declared now): pooled detection >= 30% at realized benign false alarms <= 10% on BOTH synthetic architectures, with the exact 95% lower
  bound of the detection rate above the upper bound of... (i.e. clearly above the false-alarm rate). If not met, the paper keeps the negative result.
No re-tuning after the evaluation seeds are opened.

## Amendment 9b (2026-09-30T19:10:45+05:30) -- menu extension after the FIRST dev look, before ANY evaluation/calibration seed exists
First dev result (plain log transform, results/power_menu_dev.json): best mean dev AUROC 0.746 (ewma:loss); TPR@5% 0.23 (CNN) / 0.57 (TF).
Diagnosis (dev only): raw loss jumps ~0 -> 15 (LP) / 84 (MFT) at onset, but log(loss) of a ~1e-3 quantity is so noisy that the jump is only ~4 sigma.
Menu extended with two predictable transforms, selection rule UNCHANGED (argmax of mean dev AUROC over CNN-dev and TF-dev; ties -> simpler):
  +off  : y = log(x + eps), eps = 10 x median of the channel's first 20 positive values (known from step 20 on).
  vnorm_lr : log(vnorm / lr_t) with the known learning-rate schedule (removes the LR-schedule confound by construction).
  ALLoff_{sum,max} : fusions over the six +off channels. Menu size now ~96 candidates on 15 dev seeds: dev AUROC is therefore optimistic (selection bias).
Evaluation/calibration seeds remain uncollected until the configuration is frozen.
Note (2026-09-30T19:11:03+05:30): calibration/evaluation streams (CNN 11000-11029 / 12000-12029, TF 14000-14019 / 15000-15029, MNIST 16000-16039) are now being
COLLECTED (no analysis of them is run) while the dev menu scores; they are not opened until the configuration is frozen here.

## Amendment 10 (2026-09-30T19:12:50+05:30) -- FROZEN power design (selected on dev by the declared rule); evaluation data still unopened
Dev menu result (results/power_menu_dev2.json, 68 candidates): argmax of mean dev AUROC = maxz:loss+off (CNN 0.842, TF 0.798, mean 0.820;
runner-up cusum:loss+off 0.819). FROZEN PRIMARY detector ("calibrated innovation scan", CIS):
  channel = training loss; y_t = log(loss_t + eps), eps = 10 x median of the first 20 positive losses;
  innovation residual z_t = standardized forecast residual (quadratic forecaster window 20, robust scale with floor 1.0, exactly FINAL);
  run statistic = max_t |z_t|; alarm time = first t with |z_t| > q, q = split-conformal quantile (alpha 0.05, also 0.10) of the WHOLE-RUN maxima
  of benign calibration runs (CNN 120, TF 80, MNIST 30 benign runs). Online semantics: alarm before step 150 = false alarm; first alarm >= 150 = detection, latency reported.
SECONDARY comparisons, all under the IDENTICAL conformal protocol and declared now: (B1) raw-standardized maxz of log(loss+eps) without forecaster
  (warmup mean/sd of steps 0-29); (B2) raw CUSUM on the same z; (A1) innovation maxz on plain log(loss) (no offset); (A2) innovation EWMA and
  CUSUM on loss+off; (D) innovation maxz on gradient norm +off; (C) previous guaranteed SR e-detector on curvature; (G) bounded SR e-detector on loss+off
  at its GUARANTEED threshold T/alpha (validity-preserving version). Per-attack detection, AUROC with bootstrap CI, seed-level check, latency distribution.
SUCCESS CRITERION (as in Amendment 9): pooled detection >= 30% at realized benign false alarms <= 10% on BOTH synthetic architectures. No re-tuning.
Note (2026-09-30T20:10:54+05:30): CNN calibration+evaluation streams OPENED now (frozen design, Amendment 10).
Note (2026-09-30T20:27:39+05:30): TF calibration+evaluation streams OPENED now (frozen design).

## Amendment 11 (2026-09-30T20:32:43+05:30) -- held-out synthetic results recorded (frozen CIS, alpha 0.05); criterion met
CNN (cal 120 benign runs; eval 30 seeds): CIS FA 1/120, detection 69/180 (38%, CI 31-46%); per attack lp 12, gi 0, mft 15, lp_cos 20, gi_cos 0, mft_cos 22 (of 30 each).
TF  (cal 80 benign runs; eval 30 seeds):  CIS FA 5/120, detection 119/180 (66%, CI 59-73%); lp 30, gi 0, mft 29, lp_cos 30, gi_cos 0, mft_cos 30.
SUCCESS CRITERION MET on both synthetic architectures. Secondary (reported regardless): raw CUSUM without forecaster (B2) detects MORE on the CNN (123/180 at 3/120 FA)
but only 22/180 on TF at alpha 0.05 (122/180 at alpha 0.10); bounded SR e-detector at its GUARANTEED threshold detects 0/180 on both (delay floor).
MNIST evaluation pending. Gradient inversion remains undetected in all loss/gradient-norm/velocity statistics.
Note (2026-09-30T20:52:16+05:30): MNIST calibration+evaluation streams OPENED now (frozen design).

## Amendment 12 (2026-09-30T20:53:49+05:30) -- MNIST held-out result of the frozen CIS recorded
MNIST (cal 30 benign runs, eval 30 seeds): CIS FA 1/90, detection 91/180 (51%, CI 43-58%); mft 30/30, mft_cos 30/30, lp 14/30, lp_cos 16/30, gi 0/30, gi_cos 1/30.
Baselines (same protocol): raw CUSUM no forecaster FA 17/90 det 75/180; innovation CUSUM chart det 115/180 at FA 5/90; innovation EWMA 110/180 at 2/90; raw maxz 110/180 at 4/90.
Criterion met on CNN (38%, FA 1/120), transformer (66%, FA 5/120) and MNIST (51%, FA 1/90). Forecaster-free statistics fail on at least one data set.
