<a href="paper/ieee/PID1013_CameraReady.pdf">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/plate-dark.svg" />
  <img src="assets/plate-light.svg" width="100%" alt="Drift-Aware Anytime-Valid Monitoring of Training Integrity: the innovation e-detector, and calibrated detection from the training loss. Johan S. Varughese, Mar Baselios College of Engineering and Technology. IEEE ICICAIEECE 2027, paper 1013. Panel a: on a benign transformer run under a cosine schedule, the log curvature score drifts out of a fixed-null band fitted on warmup, so a fixed null alarms. Panel b: the innovation residual of the log training loss stays flat on a benign run and under gradient inversion, and jumps past the conformal threshold at attack onset under label poisoning and malicious fine-tuning. Panel c: any distribution-free e-process is bounded by 2 to the t, so reaching threshold 20 takes 5 steps and 6000 takes 10." />
</picture>
</a>

<a href="paper/ieee/PID1013_CameraReady.pdf"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/link-paper-dark.svg" /><img src="assets/link-paper-light.svg" width="100%" alt="Paper: paper/ieee/PID1013_CameraReady.pdf" /></picture></a>
<a href="results/FROZEN_DESIGN.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/link-log-dark.svg" /><img src="assets/link-log-light.svg" width="100%" alt="Decision log: results/FROZEN_DESIGN.md" /></picture></a>

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/highlights-dark.svg" />
  <img src="assets/highlights-light.svg" width="100%" alt="Highlights. 0 of 1,600 synthetic null runs alarmed by the innovation detectors. 0 to 4 percent of benign training runs alarmed, against 80 to 100 percent for an ad hoc EWMA rule and a fixed-null e-process. 2 to the t is a ceiling on any distribution-free e-process. 66 percent of attacked transformer runs caught by the calibrated innovation scan at 4 percent false alarms; CNN 38 percent, MNIST 51 percent. 68 statistics on a pre-registered menu. 1 of 180 gradient-inversion runs detected." />
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/abstract-dark.svg" />
  <img src="assets/abstract-light.svg" width="100%" alt="1 Abstract. Monitors that watch a neural network while it trains raise an alarm when a statistic of the run crosses a threshold. When every alarm on a benign run counts as a false alarm, an ad hoc monitor and a correctly calibrated fixed-null e-process alarm on 80 to 100 percent of benign runs, because benign training is not stationary. The innovation e-detector tests the residual of a predictable forecaster rather than the score, is proved valid, and alarms on 0 to 4 percent of benign runs. A floor on detection delay that holds for every distribution-free e-process explains why guaranteed detectors detect almost nothing on the curvature score. A calibrated scan of the innovation residual of the training loss detects 38, 66 and 51 percent of attacked runs on a CNN, a transformer and MNIST at 1 to 4 percent false alarms, catches label poisoning and malicious fine-tuning, misses gradient inversion, and is matched or exceeded by simple calibrated charts on the same residual on two of three data sets." />
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/method-dark.svg" />
  <img src="assets/method-light.svg" width="100%" alt="2 Method, Figure 1. A log stream x_t (curvature score or offset training loss) is forecast by a quadratic fit to its last 20 values; the standardized innovation z_t is the clipped forecast residual over an inflated, floored MAD scale. The null is that z_t has conditional mean zero. Guaranteed branch: two-sided bets, a Shiryaev-Roberts sum, alarm at T over alpha equal to 6000, with P(alarm within T) at most alpha. Calibrated branch: the magnitude of z_t on the offset training loss, a split-conformal threshold q from benign reference runs, alarm when |z| exceeds q, with run-level false alarm at most alpha." />
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/falsealarms-dark.svg" />
  <img src="assets/falsealarms-light.svg" width="100%" alt="3 Results, Figure 2. Benign runs with any alarm on the curvature score, with exact 95 percent intervals. Small CNN: ad hoc 120 of 120, fixed null 117 of 120, residual CUSUM 117 of 120, linear innovation 2 of 120, innovation e-process 0 of 120, innovation SR 0 of 120. Tiny transformer: 120, 120, 120, 114, 1 and 5 of 120. MNIST: 90, 72, 48, 0, 0 and 0 of 90. CIFAR-10 ResNet-18: 9, 9, 8, 1, 0 and 0 of 9." />
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/table-dark.svg" />
  <img src="assets/table-light.svg" width="100%" alt="Table 1. Calibrated detection on the training loss, held-out seeds, alpha 0.05. Calibrated innovation scan: CNN 1/120 false alarms, 69/180 detected, AUROC 0.75; transformer 5/120, 119/180, 0.78; MNIST 1/90, 91/180, 0.80. Raw CUSUM with no forecaster: CNN 3/120, 123/180; transformer 6/120, 22/180; MNIST 17/90, 75/180. Innovation EWMA chart: 75/180, 111/180, 110/180. Innovation CUSUM chart: 78/180, 113/180, 115/180. SR e-detectors at their guaranteed threshold detect 0 to 7 of 180. By attack, the scan detects label poisoning in 32, 60 and 30 of 60 runs, malicious fine-tuning in 37, 59 and 60 of 60, and gradient inversion in 0, 0 and 1 of 60." />
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/limits-dark.svg" />
  <img src="assets/limits-light.svg" width="100%" alt="4 Where it breaks. Attacks are simulated, non-adaptive and blatant; runs are 300 steps; MNIST is the only real data set for the loss; gradient inversion is invisible; the innovation null is not testable in general and conformal thresholds need exchangeable benign runs; simple charts on the same residual match or exceed the primary detector on two of three data sets. Errors made and caught: benign-schedule alarms once scored as detections; one-sided evidence with the wrong sign; a one-sided bound on a two-sided test; a ranking on ten seeds that reversed on fifty; an offset on the log of a near-zero loss." />
</picture>

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/head-quickstart-dark.svg" />
  <img src="assets/head-quickstart-light.svg" width="100%" alt="5 Quick start" />
</picture>

Python 3.10 or newer. Everything runs on a CPU.

```bash
git clone https://github.com/jo-sh-varughese/OTSD--Trajectory-Curvature-Monitoring-for-Early-Detection-of-Adversarial-Training-Attacks.git otsd
cd otsd
pip install -r requirements.txt
python -m pytest tests/test_innovation.py tests/test_power.py tests/test_spc.py tests/test_eprocess.py -q   # 44 tests
```

**The guaranteed detector.** Feed it one positive number per training step: a loss, a gradient norm, a curvature score. It stays anytime-valid while the stream drifts, as long as the drift is something a local quadratic forecast can follow.

```python
from src.monitor.innovation import InnovationEDetector, IEDConfig

# the frozen final design (results/FROZEN_DESIGN.md, Amendment 3)
cfg = IEDConfig(null="forecast", evidence="sr", poly=2, fit_window=20,
                incr_floor=1.0, B=3.0, rho2=10.0)
det = InnovationEDetector(cfg)

T, alpha = 300, 0.05
for step, score in enumerate(stream):
    det.update(step, score)

alarm = det.first_crossing(T / alpha)   # None, or the alarm step. P(any alarm within T) <= alpha under the null.
```

**The calibrated innovation scan.** This one detects attacks. Its threshold comes from benign reference runs, so the guarantee holds at the level of whole runs and needs those runs to be exchangeable.

```python
import numpy as np
from scripts.power_menu import channel_series, offset_input

def innovation(loss):                                   # |z_t| of log(loss + eps), step by step
    return channel_series(offset_input(np.asarray(loss)))["maxz"]

# split-conformal threshold from m benign reference runs (Proposition 3; needs m >= 19 at alpha = 0.05)
S = np.sort([innovation(run)[1].max() for run in benign_losses])
q = S[int(np.ceil((len(S) + 1) * (1 - 0.05))) - 1]

steps, z = innovation(new_run_loss)
alarm = steps[np.argmax(z > q)] if (z > q).any() else None
```

On the transformer calibration streams in `streams_m/cal_tf.npz` this gives q = 30742.8, the threshold behind Table 1.

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/head-reproduce-dark.svg" />
  <img src="assets/head-reproduce-light.svg" width="100%" alt="6 Reproduce the paper" />
</picture>

The recorded streams are in the repository, so steps 2 to 4 run without retraining anything. Seed sets are listed in [`results/FROZEN_DESIGN.md`](results/FROZEN_DESIGN.md); no evaluation seed entered any design choice.

```bash
# 1. record per-step streams (optional: streams/ and streams_m/ already hold them)
python scripts/collect_streams.py --model small_cnn --seeds 5000-5014 --out streams/fresh_cnn.npz
python scripts/collect_streams_multi.py --model tiny_transformer --seeds 15000-15029 --out streams_m/eval_tf.npz
python scripts/collect_streams_multi.py --dataset mnist --seeds 16000-16039 --out streams_m/mnist.npz

# 2. replay every detector on identical streams
python scripts/replay_detectors.py streams/fresh_cnn.npz results/final_fresh_cnn.json     # curvature score
python scripts/final_power_eval.py streams_m/cal_tf.npz streams_m/eval_tf.npz results/power_final_tf.json
python scripts/final_power_eval.py streams_m/mnist.npz streams_m/mnist.npz results/power_final_mnist.json --real
python scripts/synthetic_null_table.py results/synthetic_null.json --runs 200

# 3. tables, number macros and figures (the paper never hand-types a result)
python paper/ieee/make_tables.py
python paper/ieee/make_power_numbers.py
python paper/ieee/figs_v2.py && python paper/ieee/figs_v3.py

# 4. the paper, and the plates on this page
cd paper/ieee && pdflatex main && pdflatex main && cd ../..
python assets/make_plates.py
```

On Windows, every script that starts a process pool already guards its entry point with `if __name__ == "__main__":`. Keep that guard in anything you add. Without it, spawn-based multiprocessing re-runs the script in every worker. ResNet-18 streams need about 1.5 GB per process.

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/head-repository-dark.svg" />
  <img src="assets/head-repository-light.svg" width="100%" alt="7 Repository" />
</picture>

| Path | What it holds |
| :--- | :--- |
| [`src/monitor/innovation.py`](src/monitor/innovation.py) | `InnovationEDetector`: forecast or fixed null, cumulative or Shiryaev–Roberts evidence, bounded or sub-Gaussian bets |
| [`src/monitor/eprocess.py`](src/monitor/eprocess.py) | Fixed-null betting e-processes and the tolerance-bound calibration used as baselines |
| [`src/monitor/spc.py`](src/monitor/spc.py) | EWMA, CUSUM and Page–Hinkley charts on residuals or raw streams |
| [`src/monitor/trajectory.py`](src/monitor/trajectory.py) | The O(d) curvature score of the optimization path, from 8 parameter snapshots |
| [`src/attacks`](src/attacks/__init__.py), [`src/models`](src/models/__init__.py) | Label poisoning, gradient inversion and malicious fine-tuning; the small CNN and tiny transformer |
| [`scripts/`](scripts) | Stream collection, detector replay, the 68-statistic menu, the final evaluation and analyses |
| [`streams/`](streams), [`streams_m/`](streams_m) | Recorded per-step streams: curvature only, and six channels (curvature, loss, gradient norm, velocity, smoothness, divergence) |
| [`results/`](results) | Every result JSON and log behind the paper, and the timestamped decision log `FROZEN_DESIGN.md` |
| [`paper/ieee/`](paper/ieee) | Manuscript source, generated tables and number macros, figure scripts, camera-ready PDF |
| [`tests/`](tests) | Validity on synthetic nulls, the SR identity, conformal calibration, documented limitations |
| [`assets/`](assets) | The plates on this page and the script that draws them from `results/` |

This repository began as OTSD, a trajectory-curvature monitor. The curvature score is still one of the streams. The paper shows that guaranteed detectors on it detect almost nothing, and that the training loss carries the signal.

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/head-cite-dark.svg" />
  <img src="assets/head-cite-light.svg" width="100%" alt="8 Citation" />
</picture>

```bibtex
@inproceedings{varughese2027driftaware,
  author    = {Varughese, Johan S.},
  title     = {Drift-Aware Anytime-Valid Monitoring of Training Integrity: The Innovation
               E-Detector and Calibrated Detection from the Training Loss},
  booktitle = {International Conference on Intelligent Computing, Artificial Intelligence on
               Electrical, Electronics \& Computer Engineering (ICICAIEECE)},
  year      = {2027},
  note      = {Paper ID 1013. Accepted}
}
```

<sub>The PDF in <code>paper/ieee/</code> is the author's accepted manuscript. Once the proceedings are published, the IEEE version is the version of record. Personal use of this material is permitted; any other use requires permission from IEEE.</sub>

<br/>

<a href="mailto:johan.varughesee@gmail.com"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/link-mail-dark.svg" /><img src="assets/link-mail-light.svg" width="100%" alt="Email: johan.varughesee@gmail.com" /></picture></a>
<a href="https://orcid.org/0009-0008-7393-6228"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/link-orcid-dark.svg" /><img src="assets/link-orcid-light.svg" width="100%" alt="ORCID: 0009-0008-7393-6228" /></picture></a>
<a href="https://github.com/jo-sh-varughese"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/link-profile-dark.svg" /><img src="assets/link-profile-light.svg" width="100%" alt="Author profile: github.com/jo-sh-varughese" /></picture></a>

<sub>Code released under the [MIT License](LICENSE). Plates set in STIX Two Text and STIX Two Math (SIL Open Font License), embedded as subsets.</sub>
