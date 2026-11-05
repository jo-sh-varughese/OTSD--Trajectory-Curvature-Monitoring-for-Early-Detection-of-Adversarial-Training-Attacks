import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 7,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
C = {"adhoc": "#0072B2", "single": "#D55E00", "restart": "#009E73", "ink": "#222222"}
NL = "\n"

# ---- Fig 1: pipeline -------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.5, 1.55)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.4)
boxes = [(0.1, "Curvature" + NL + r"stream $C_t$"),
         (2.6, "Calibrate null" + NL + r"$(\mu_0,\sigma_0)$" + NL + "from warmup"),
         (5.1, "Standardize," + NL + "clip to" + NL + r"$Y_t\in[0,1]$"),
         (7.6, r"Bet on $Y_t$:" + NL + "mixture over" + NL + r"$\lambda_k$ grid")]
for x, t in boxes:
    ax.add_patch(FancyBboxPatch((x, 1.6), 2.3, 1.9, boxstyle="round,pad=0.03", fc="#F2F2F2", ec=C["ink"], lw=0.6))
    ax.text(x + 1.15, 2.55, t, ha="center", va="center", fontsize=6.2)
for x in (2.4, 4.9, 7.4):
    ax.add_patch(FancyArrowPatch((x, 2.55), (x + 0.2, 2.55), arrowstyle="-|>", mutation_scale=6, lw=0.6, color=C["ink"]))
ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 0.9, boxstyle="round,pad=0.03", fc="white", ec=C["restart"], lw=0.9))
ax.text(5, 0.55, r"$E_t=\sum_k w_k\prod_{s\leq t}(1+\lambda_k(Y_s-1/2))$;  alarm if $E_t\geq 1/\alpha$  (Ville: $P_{H_0}\leq\alpha$)",
        ha="center", va="center", fontsize=6.2)
ax.add_patch(FancyArrowPatch((8.75, 1.55), (8.75, 1.05), arrowstyle="-|>", mutation_scale=6, lw=0.6, color=C["ink"]))
fig.savefig("fig_pipeline.pdf", bbox_inches="tight"); plt.close(fig)

# ---- Fig 2: horizon sweep (two panels, no dual axis) ----------------------
steps = [35, 60, 90, 150]; fa = [0, 2, 5, 5]; me = [0.98, 157, 5.6e9, 2.2e24]
fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.6))
a.plot(steps, [f / 10 for f in fa], "o-", color=C["single"], lw=1.2, ms=3.5)
a.set_ylim(-0.03, 1); a.set_xlabel("Monitoring steps"); a.set_ylabel("Benign false-alarm rate"); a.set_xticks(steps)
b.semilogy(steps, me, "s-", color=C["single"], lw=1.2, ms=3.5)
b.axhline(20, color=C["ink"], lw=0.6, ls="--"); b.text(62, 60, r"$1/\alpha=20$", fontsize=6)
b.set_xlabel("Monitoring steps"); b.set_ylabel(r"Mean $\max_t E_t$"); b.set_xticks(steps)
for x in (a, b):
    x.spines[["top", "right"]].set_visible(False); x.tick_params(width=0.5, length=2, labelsize=6)
a.set_title("(a) false alarms", fontsize=7); b.set_title("(b) accumulated evidence", fontsize=7)
fig.tight_layout(pad=0.4); fig.savefig("fig_horizon.pdf"); plt.close(fig)

# ---- Fig 3: real-data AUROC ------------------------------------------------
data = {"MNIST": {"LP": (0.676, 0.000, 0.906), "GI": (0.699, 0.000, 0.744), "MFT": (0.793, 0.141, 0.500)},
        "CIFAR-10": {"LP": (0.467, 0.000, 0.778), "GI": (0.551, 0.000, 0.778), "MFT": (0.579, 0.668, 0.500)}}
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.55), sharey=True)
for ax, (ds, d) in zip(axs, data.items()):
    x = np.arange(3); w = 0.26
    for i, (c, l) in enumerate([(C["adhoc"], "Ad hoc"), (C["single"], "Single e-process"), (C["restart"], "Restart mixture")]):
        ax.bar(x + (i - 1) * w, [d[k][i] for k in d], w * 0.92, color=c, label=l)
    ax.axhline(0.5, color=C["ink"], lw=0.5, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(list(d)); ax.set_title(ds, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(width=0.5, length=2, labelsize=6)
axs[0].set_ylabel("AUROC"); axs[0].set_ylim(0, 1)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="lower center", fontsize=5.8, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(pad=0.4, rect=(0, 0.08, 1, 1)); fig.savefig("fig_realdata.pdf", bbox_inches="tight"); plt.close(fig)
