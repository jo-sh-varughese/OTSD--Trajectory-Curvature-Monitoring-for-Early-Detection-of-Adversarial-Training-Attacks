"""figs_v3.py -- evaluation-architecture diagram, benign false-alarm chart, ROC curves.
Run from repo root: python paper/ieee/figs_v3.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "paper/ieee/"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
INK = "#222222"
COL = {"adhoc": "#7f7f7f", "fixed": "#D55E00", "lin": "#E69F00", "fin": "#0072B2", "finsr": "#56B4E9",
       "blue": "#0072B2", "green": "#009E73", "grey": "#F2F2F2"}
NL = "\n"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=0.5, length=2, labelsize=6)


def box(ax, x, y, w, h, text, fc=COL["grey"], ec=INK, fs=6.0, lw=0.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, p, q, color=INK):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=0.7, color=color,
                                 shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- evaluation architecture
fig, ax = plt.subplots(figsize=(7.2, 1.4))
ax.set_xlim(0, 20); ax.set_ylim(0, 6.2); ax.axis("off")
# column headers
for x, t in ((0.1, "1  Training runs"), (4.65, "2  Stream"), (8.25, "3  Detectors (replayed)"),
             (12.95, "4  Alarm rule"), (16.45, "5  Metrics")):
    ax.text(x, 5.95, t, fontsize=6.6, fontweight="bold", va="center")
box(ax, 0.1, 3.35, 4.1, 2.2, "Data: synthetic images," + NL + "MNIST, CIFAR-10" + NL + "Models: CNN, transformer," + NL + "ResNet-18", fs=5.7)
box(ax, 0.1, 0.25, 4.1, 2.75, "10 conditions, 300 steps" + NL + "benign: constant LR, cosine," + NL + "curriculum, grad-clip" + NL + "attacked (onset 150):" + NL + "LP, GI, MFT x {const, cosine}", fs=5.2)
box(ax, 4.65, 2.0, 3.15, 2.35, "Recorded streams" + NL + "curvature, loss," + NL + "gradient norm" + NL + "(same for all" + NL + "detectors)", fs=5.2, fc="white", ec=COL["blue"], lw=0.9)
box(ax, 8.25, 4.0, 4.3, 1.5, "Ad hoc EWMA", fs=5.9)
box(ax, 8.25, 2.3, 4.3, 1.45, "Fixed-null e-process" + NL + "(cumulative, SR)", fs=5.9)
box(ax, 8.25, 0.25, 4.3, 1.8, "Innovation e-detector" + NL + "forecast + scale, two-sided" + NL + "bets, SR sum", fs=5.9, fc="white", ec=COL["blue"], lw=1.1, bold=False)
box(ax, 12.95, 3.05, 3.2, 2.4, "Guaranteed" + NL + r"$1/\alpha$ (cum.)" + NL + r"$T/\alpha$ (SR)", fs=5.9)
box(ax, 12.95, 0.25, 3.2, 2.4, "Split-conformal" + NL + "run-level threshold" + NL + "from benign" + NL + "reference runs", fs=5.9)
box(ax, 16.45, 3.7, 3.45, 1.75, "False alarms" + NL + "(benign runs)", fs=5.9, ec=COL["green"], lw=0.9)
box(ax, 16.45, 1.85, 3.45, 1.55, "Detection" + NL + "(attacked runs)", fs=5.9, ec=COL["green"], lw=0.9)
box(ax, 16.45, 0.25, 3.45, 1.35, "AUROC [95% CI]", fs=5.9, ec=COL["green"], lw=0.9)
arrow(ax, (4.2, 4.5), (4.65, 3.6)); arrow(ax, (4.2, 1.6), (4.65, 2.75))
for yy in (4.75, 3.05, 1.15):
    arrow(ax, (7.8, 3.2), (8.25, yy))
for yy in (4.75, 3.0, 1.15):
    arrow(ax, (12.55, yy), (12.95, 3.9 if yy > 2 else 1.45))
for yy in (4.6, 2.6, 0.95):
    arrow(ax, (16.15, 4.0 if yy > 3 else 1.6), (16.45, yy))
ax.text(10.0, -0.12, "Seeds: development (design) / calibration / held-out evaluation; every selection rule is logged before its experiment runs.",
        ha="center", va="top", fontsize=5.6, style="italic")
fig.savefig(OUT + "fig_eval_arch.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- benign false alarms (grouped bars, CI)
A = json.load(open("results/analysis_final.json"))
M = json.load(open("results/analysis_mnist.json"))
C = json.load(open("results/analysis_cifar.json")) if os.path.exists("results/analysis_cifar.json") else None
sets = [("small CNN\n(120 runs)", A["cnn"]), ("tiny transformer\n(120 runs)", A["tf"]),
        ("MNIST\n(90 runs)", M), ("CIFAR-10\n(9 runs)", C)]
series = [("adhoc", "Ad hoc EWMA", COL["adhoc"]), ("fixed_cum", "Fixed null (cum.)", COL["fixed"]),
          ("spc_cusum_res", "Residual CUSUM chart", "#CC79A7"),
          ("lin_cum", "Innovation, linear (cum.)", COL["lin"]), ("forecast_cum", "Innovation (cum.)", COL["fin"]),
          ("forecast_sr", "Innovation (SR)", COL["finsr"])]
fig, ax = plt.subplots(figsize=(7.2, 1.1))
w = 0.14
x0 = np.arange(len(sets))
for i, (key, lab, c) in enumerate(series):
    ys, lo, hi = [], [], []
    for _, S in sets:
        k, n, ci = S[key]["model_fa"]
        ys.append(k / n); lo.append(k / n - ci[0]); hi.append(ci[1] - k / n)
    ax.bar(x0 + (i - 2.5) * w, ys, w * 0.92, color=c, label=lab, yerr=[lo, hi],
           error_kw=dict(lw=0.6, capsize=1.2, ecolor=INK))
ax.axhline(0.05, color=INK, lw=0.6, ls="--", label=r"nominal $\alpha=0.05$")
ax.set_xticks(x0); ax.set_xticklabels([s for s, _ in sets], fontsize=6.2)
ax.set_ylabel("benign runs with an alarm"); ax.set_ylim(0, 1.08); clean(ax)
ax.legend(fontsize=5.4, frameon=False, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.2))
fig.tight_layout(pad=0.4)
fig.savefig(OUT + "fig_fa_bars.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- ROC
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.8), sharey=True)
for ax, (arch, title) in zip(axs, (("cnn", "small CNN"), ("tf", "tiny transformer"))):
    for det, c, lab in (("adhoc", COL["adhoc"], "ad hoc"), ("fixed_sr", COL["fixed"], "fixed null"),
                        ("forecast_sr", COL["fin"], "innovation")):
        f, t = A[arch][det]["roc"]
        a = A[arch][det]["auroc"][0]
        ax.plot(f, t, color=c, lw=0.9, label=f"{lab} ({a:.2f})")
    ax.plot([0, 1], [0, 1], color=INK, lw=0.5, ls=":")
    ax.set_title(title, fontsize=6.5); ax.set_xlabel("benign false-alarm rate", fontsize=6); clean(ax)
    ax.legend(fontsize=5.0, frameon=False, loc="lower right")
axs[0].set_ylabel("detection rate", fontsize=6)
fig.tight_layout(pad=0.4)
fig.savefig(OUT + "fig_roc3.pdf", bbox_inches="tight")
plt.close(fig)
print("figs v3 done")
