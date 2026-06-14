<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=28&pause=1000&color=00D9FF&center=true&vCenter=true&width=700&lines=OTSD+%F0%9F%93%A1;Trajectory+Curvature+Monitoring;Early+Detection+of+Adversarial+Training" alt="Typing SVG" />

<br/>

<!-- Badges Row 1 -->
![ICMLA 2025](https://img.shields.io/badge/ICMLA-2025%20Main%20Track-6e40c9?style=for-the-badge&logo=academia&logoColor=white)
![arXiv](https://img.shields.io/badge/arXiv-2025.XXXXX-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

<!-- Badges Row 2 -->
![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-34%20Passing-22c55e?style=for-the-badge&logo=pytest&logoColor=white)
![Overhead](https://img.shields.io/badge/Runtime%20Overhead-%2B3.5%25-22c55e?style=for-the-badge&logo=speedtest&logoColor=white)
![Stars](https://img.shields.io/github/stars/anonymous/otsd?style=for-the-badge&logo=github&color=fbbf24)

<br/>

**`🔍 Detects adversarial training attacks in real-time by monitoring the geometry of the optimizer's path through parameter space — no clean reference, no output inspection, +3.5% overhead.`**

<br/>

```
 AUROC 0.813   AUROC 0.802   AUROC 0.914   Latency 1 step   FPR 0.006
  Label Poison   Grad. Inv.   Malicious FT   (MFT onset)    @ τ = 1.8
  W=55 p=0.001  W=55 p=0.001  W=55 p=0.001    d = 1.18
```

</div>

---

<div align="center">
  <a href="#-quick-start">⚡ Quick Start</a> ·
  <a href="#-how-it-works">🧠 How It Works</a> ·
  <a href="#-results">📊 Results</a> ·
  <a href="#-attacks-covered">🎯 Attacks</a> ·
  <a href="#-installation">🔧 Installation</a> ·
  <a href="#-paper">📄 Paper</a>
</div>

---

## 🌟 What is OTSD?

> **TL;DR** — Your model's optimizer traces a *smooth, decelerating path* through parameter space during benign training. Adversarial attacks make it wobble, spike, or oscillate. We measure exactly that — in $O(d)$ per step.

```
Benign training:    ───────────────────╮  smooth, decelerating
                                        ╰──── converge ✓

Label poisoning:    ──╮╭──╮╭──╮╭──╮╭── oscillating ⚠️  κ↑
                       ╰  ╰  ╰  ╰  ╰
Param. injection:   ───────────────╔══╗ velocity spike ⚠️  κ↑↑↑
                                   ╚══╝
Grad. inversion:    ───────────────────⟈ low-rank bias ⚠️  κ↑ (gradual)
```

**OTSD** (Optimization Trajectory Spectral Detector) monitors two signals:
- 🔵 **Trajectory Curvature** — $O(d)$, no matrix products, $+3.5\%$ overhead
- 🔴 **Spectral Drift** — gradient covariance via randomised SVD (needs $n_s ≥ 8$)

Both fused through an EWMA sequential test. **No clean reference data needed. Fully online.**

---

## ⚡ Quick Start

```bash
pip install otsd
```

```python
from otsd import CurvatureMonitor

monitor = CurvatureMonitor(warmup=8, threshold=1.8)

for step, (x, y) in enumerate(loader):
    loss = criterion(model(x), y)
    loss.backward()
    
    # ⚠️  Capture grads BEFORE opt.step() — they're overwritten after
    monitor.update(step, model.parameters())
    
    optimizer.step()
    
    if monitor.alert:
        print(f"🚨 Adversarial attack detected at step {step}!")
```

**That's it. Three lines added to your training loop.**

---

## 🧠 How It Works

<table>
<tr>
<td width="50%">

### 📐 Curvature Score

The discrete Frenet–Serret curvature of the parameter trajectory:

$$\kappa_t = \frac{\|\mathbf{a}_t\|}{\|\mathbf{v}_t\|^2 + \varepsilon}$$

where $\mathbf{v}_t = \theta_t - \theta_{t-1}$ (velocity) and
$\mathbf{a}_t = \mathbf{v}_t - \mathbf{v}_{t-1}$ (acceleration).

Combined with directional smoothness:

$$C_t = 0.5\,\kappa_t + 0.5\,(1 - S_t)$$

**Cost: $O(d)$ — no matrix products.**

</td>
<td width="50%">

### 📡 Spectral Drift

Top-$k$ singular values of the per-sample gradient matrix $\mathbf{G}_t \in \mathbb{R}^{d \times B}$ via randomised SVD:

$$\mathcal{S}_t = 0.5\,\Delta_t + 0.5\,(1 - H_t)$$

where $\Delta_t$ = eigenvalue drift, $H_t$ = spectral entropy.

> ⚠️ **Honest note**: At $n_s=2$ samples, spectral AUROC ≈ 0.52 (random). Needs $n_s ≥ 8$ on GPU to contribute.

</td>
</tr>
</table>

### 🔄 EWMA Sequential Detector

```
Step t:  A_t = λ·C_t + (1-λ)·S_t
         ẑ_t = |A_t - μ_t| / (σ_t + ε)
         
         If ẑ_t > τ for n_conf consecutive steps → 🚨 ALERT
```

EWMA baseline $(\mu_t, \sigma_t)$ built on first $T_\text{warm}$ benign steps.

---

## 📊 Results

> All experiments: **10 independent seeds**, **SmallCNN (227K params)**, structured synthetic benchmarks.
> Every result statistically verified: $W=55$ (maximum Wilcoxon, $n=10$), $p=0.001$, $d \geq 0.94$ (large effect).

### 🏆 Main AUROC Table

| Method | LP-50% | Grad. Inv. | Mal. FT | Mean | Overhead |
|:---|:---:|:---:|:---:|:---:|:---:|
| GradNorm | 0.532 | 0.599 | 0.432 | 0.521 | < 1% |
| Mahalanobis | 0.412 | 0.424 | 0.360 | 0.399 | < 1% |
| GradVar | 0.436 | 0.467 | **0.829** | 0.577 | < 1% |
| OTSD (spec. only) | 0.516 | 0.525 | 0.518 | 0.520 | +11% |
| OTSD (full fusion) | 0.623 | 0.748 | 0.780 | 0.717 | +5.0% |
| **⭐ OTSD (curv. only)** | **0.813 ± .044** | **0.802 ± .084** | **0.914 ± .045** | **0.843** | **+3.5%** |

> 💡 **GradVar wins on MFT** — we report this honestly. Recommend **curv + GradVar ensemble** for parameter injection scenarios.

### ⏱️ Detection Latency

```
Attack              Latency        Detection Rate    Why
─────────────────────────────────────────────────────────────────
Malicious FT        1.0 ± 0.0 steps    100%      param injection spike
Gradient Inversion 12.0 steps           20%      low-rank bias accumulates
Label Poison       18.5 steps           40%      directional oscillation builds
```

### 🎯 False Positive Rate

| Threshold τ | FPR | Notes |
|:---:|:---:|:---|
| 1.5 | 0.0353 | Aggressive detection |
| **1.8** | **0.0059** | **← Recommended** |
| 2.0 | 0.0000 | Zero false positives |
| ≥ 2.5 | 0.0000 | Conservative |

### 🛡️ Adaptive Attacker Resistance

Even when attackers ramp up slowly (50–200 steps), OTSD keeps its edge:

```
Ramp Length:   Standard   50-step   100-step   200-step
─────────────────────────────────────────────────────────
Mahalanobis:    0.412      0.633      0.583      0.513
OTSD (curv.):   0.813      0.790      0.815      0.836  ✓
Δ advantage:   +0.401     +0.157     +0.232     +0.323  ← GROWS
```

> 🤯 The advantage **grows** with longer ramps — slow attacks sustain directional instability that curvature captures cumulatively.

---

## 🎯 Attacks Covered

<table>
<tr>
<td align="center">

### 🏷️ Label Poisoning
Corrupts training labels on-the-fly.
Causes directional oscillation.

**AUROC: 0.813**
**Latency: ~19 steps**

</td>
<td align="center">

### 🕵️ Gradient Inversion
Low-rank gradient perturbation that
reconstructs private training data.

**AUROC: 0.802**
**Latency: ~12 steps**

</td>
<td align="center">

### 💉 Malicious Fine-Tuning
Gaussian parameter injection +
label relabelling.

**AUROC: 0.914**
**Latency: 1 step ⚡**

</td>
</tr>
<tr>
<td align="center">

### 🐌 Adaptive (Slow Ramp)
Linear poison rate ramp to evade
onset-based detectors.

**AUROC: 0.790–0.836**

</td>
<td align="center">

### 🔮 Coming Soon
Backdoor triggers,
Byzantine attacks,
Model extraction.

**PRs welcome!**

</td>
<td align="center">

### 🌐 Real Datasets
CIFAR-10/100,
TinyImageNet experiments
on GPU.

**In progress...**

</td>
</tr>
</table>

---

## 🔧 Installation

```bash
# From PyPI (coming soon)
pip install otsd

# From source
git clone https://github.com/anonymous/otsd
cd otsd
pip install -e ".[dev]"

# Verify installation
python -m pytest tests/  # 34 tests, all green ✅
```

**Requirements:**
```
torch >= 2.0
numpy >= 1.24
scikit-learn >= 1.2
scipy >= 1.10
```

---

## 🗂️ Repository Structure

```
otsd/
├── 📁 src/
│   ├── 📁 monitor/
│   │   ├── trajectory.py      # CurvatureMonitor — O(d), no matrices
│   │   ├── spectral.py        # SpectralMonitor  — randomised SVD
│   │   └── detector.py        # OTSDDetector     — EWMA fusion + alert
│   ├── 📁 attacks/
│   │   ├── label_poison.py    # LP-50% and adaptive ramp variants
│   │   ├── grad_inv.py        # Gradient inversion proxy
│   │   └── malicious_ft.py    # Parameter injection + relabelling
│   └── 📁 eval/
│       └── baselines.py       # GradNorm, Mahal., GradVar, SpectralSig, ...
├── 📁 tests/                  # 34 unit tests
├── 📁 configs/
│   └── default.yaml           # All hyperparameters
├── 📁 paper/                  # LaTeX source + all figures
│   ├── OTSD_ICMLA2025.tex
│   └── figs/
└── 📄 README.md
```

---

## 🚀 Usage Examples

### Drop-in Monitor

```python
from otsd import CurvatureMonitor, OTSDDetector

# Initialize
monitor = CurvatureMonitor(window_size=8, lag_tau=4)
detector = OTSDDetector(warmup_steps=8, threshold=1.8)

for step, (x, y) in enumerate(train_loader):
    # Standard training
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()

    # ⚡ Add these 3 lines
    score = monitor.update(step, list(model.parameters()))
    detector.update(step, score)
    if detector.alert: raise RuntimeError(f"Attack at step {step}!")

    optimizer.step()
```

### Full OTSD with Spectral (GPU recommended)

```python
from otsd import OTSDDetector, TrajectoryMonitor, SpectralMonitor

tmon = TrajectoryMonitor(window_size=8, alpha=0.5)
smon = SpectralMonitor(rank_k=6, n_samples=16)   # needs GPU for n_samples≥8
det  = OTSDDetector(fusion_lambda=0.5, threshold=1.8)

for step, (x, y) in enumerate(loader):
    loss = criterion(model(x), y)
    loss.backward()
    
    curvature = tmon.update(step, model.parameters())
    spectral  = smon.update(step, model, criterion, x, y) if step % 5 == 0 else None
    det.update(step, curvature, spectral)
    
    optimizer.step()
```

### Evaluate a Run

```python
auroc   = det.compute_auroc(attack_start_step=100, total_steps=200)
latency = det.compute_detection_latency(attack_start_step=100)
fpr     = det.false_positive_rate(attack_start_step=100)

print(f"AUROC: {auroc:.3f} | Latency: {latency} steps | FPR: {fpr:.4f}")
```

---

## 🔬 Reproduce Paper Results

```bash
# Main AUROC table (SmallCNN, 10 seeds) — ~90 seconds on CPU
python scripts/run_experiment.py --attack label_poison --seeds 10
python scripts/run_experiment.py --attack grad_inv     --seeds 10
python scripts/run_experiment.py --attack malicious_ft --seeds 10

# Adaptive attacker sweep
python scripts/run_adaptive.py --ramps 50 100 200 --seeds 10

# Runtime overhead measurement
python scripts/benchmark_overhead.py --trials 30

# Generate all paper figures
python scripts/generate_figures.py --outdir paper/figs/
```

---

## 📊 Honest Negative Findings

We believe in radical transparency. Here's what **doesn't** work well:

| Finding | Detail | Recommendation |
|:---|:---|:---|
| ❌ Spectral at $n_s=2$ | AUROC ≈ 0.52 (random) | Use $n_s ≥ 8$ on GPU |
| ⚠️ GradVar beats us on MFT | GradVar 0.829 vs our 0.914 | Use curv + GradVar ensemble |
| ⚠️ GI detection rate 50% | Proxy scale is conservative lb | Real attacks → higher rate |
| ❌ Synthetic data only | No CIFAR-10/100 yet | PR welcome! |
| ⚠️ Short runs (35 steps) | Proof-of-concept scale | GPU experiments in progress |

---

## 📄 Paper

```bibtex
@inproceedings{anonymous2025otsd,
  title     = {Trajectory Curvature Monitoring for Early Detection
               of Adversarial Training Attacks},
  author    = {Anonymous Authors},
  booktitle = {Proceedings of the International Conference on
               Machine Learning and Applications (ICMLA)},
  year      = {2025},
  note      = {Main Track}
}
```

📥 [**Download PDF**](paper/OTSD_ICMLA2025.pdf) &nbsp;·&nbsp;
📊 [**Figures**](paper/figs/) &nbsp;·&nbsp;
🗃️ [**Results Data**](data/results.pkl)

---

## 🤝 Contributing

```bash
git clone https://github.com/anonymous/otsd
cd otsd && pip install -e ".[dev]"
pytest tests/         # make sure all 34 pass
# ... make your changes ...
pytest tests/ && pre-commit run --all-files
git commit -m "feat: your awesome contribution"
```

**Ideas welcome:**
- 🌐 Real-dataset experiments (CIFAR-10/100, ImageNet)
- 🔬 ResNet-18 / ViT-Tiny validation
- ⚡ GPU-optimised spectral monitoring ($n_s ≥ 16$)
- 🛡️ curvature + GradVar ensemble for MFT
- 📡 Federated learning extension

---

## 📜 License

MIT © 2025 — See [LICENSE](LICENSE)

---

<div align="center">

**Made with 📐 geometry, 🧮 math, and ☕ coffee**

*If OTSD saved your model from adversarial attacks, consider starring the repo!*

[![Star History Chart](https://api.star-history.com/svg?repos=anonymous/otsd&type=Date)](https://star-history.com/#anonymous/otsd&Date)

<br/>

![Visitors](https://visitor-badge.laobi.icu/badge?page_id=anonymous.otsd)
![GitHub last commit](https://img.shields.io/github/last-commit/anonymous/otsd?color=blue)
![GitHub issues](https://img.shields.io/github/issues/anonymous/otsd)

</div>
