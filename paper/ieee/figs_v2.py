import json, math, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
os.chdir(os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from src.monitor.innovation import InnovationEDetector, IEDConfig
from scripts.replay_detectors import COMMON, FINAL, LIN

OUT = "paper/ieee/"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
COL = {"fixed": "#D55E00", "lin": "#E69F00", "final": "#0072B2", "adhoc": "#666666", "ink": "#222222",
       "benign": "#009E73", "atk": "#CC79A7"}
NL = "\n"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(width=0.5, length=2, labelsize=6)


def run(arr, **kw):
    cfg = IEDConfig(**{**COMMON, **kw})
    d = InnovationEDetector(cfg); f = []; ls = []
    for t, v in enumerate(arr):
        f.append(d._forecast(len(d._x)) if v > 1e-9 else np.nan)
        d.update(t, float(v))
        ls.append(d._hist[-1].log_stat)
    return np.array(f, dtype=float), np.array(ls)


# ---------------- Fig: pipeline ----------------
fig, ax = plt.subplots(figsize=(3.5, 1.9)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.6)
row1 = [(0.05, "Score" + NL + r"$C_t$" + NL + r"$x_t=\log C_t$"),
        (2.55, "Forecast" + NL + r"$f_t$ from $x_{<t}$" + NL + "(quadratic)"),
        (5.05, "Robust scale" + NL + r"$s_t$ (MAD," + NL + "inflated, floor)"),
        (7.55, r"Residual" + NL + r"$z_t=(x_t-f_t)/s_t$" + NL + r"clip to $\pm B$")]
for x, tx in row1:
    ax.add_patch(FancyBboxPatch((x, 3.2), 2.4, 2.0, boxstyle="round,pad=0.03", fc="#F2F2F2", ec=COL["ink"], lw=0.6))
    ax.text(x + 1.2, 4.2, tx, ha="center", va="center", fontsize=5.9)
for x in (2.45, 4.95, 7.45):
    ax.add_patch(FancyArrowPatch((x, 4.2), (x + 0.1, 4.2), arrowstyle="-|>", mutation_scale=5, lw=0.6, color=COL["ink"]))
ax.add_patch(FancyBboxPatch((0.05, 1.45), 4.7, 1.3, boxstyle="round,pad=0.03", fc="white", ec=COL["final"], lw=0.9))
ax.text(2.4, 2.1, r"Two-sided bets, $\lambda_k$ grid:" + NL + r"$Y^{\pm}_t=\frac{1}{2}\pm\frac{z_t}{2B}$", ha="center", va="center", fontsize=5.9)
ax.add_patch(FancyBboxPatch((5.25, 1.45), 4.7, 1.3, boxstyle="round,pad=0.03", fc="white", ec=COL["final"], lw=0.9))
ax.text(7.6, 2.1, r"SR e-detector" + NL + r"$M_t=\sum_k w_k\,(1+M_{t-1}^{k})(1+\lambda_k(Y_t-\frac{1}{2}))$", ha="center", va="center", fontsize=5.6)
ax.add_patch(FancyBboxPatch((1.6, 0.05), 6.8, 0.8, boxstyle="round,pad=0.03", fc="white", ec=COL["benign"], lw=0.9))
ax.text(5.0, 0.45, r"alarm if $M_t\geq T/\alpha$  $\Rightarrow$  $P_{H_0}(\mathrm{alarm\ within}\ T)\leq\alpha$", ha="center", va="center", fontsize=6)
ax.add_patch(FancyArrowPatch((8.75, 3.15), (8.75, 2.8), arrowstyle="-|>", mutation_scale=5, lw=0.6, color=COL["ink"]))
ax.add_patch(FancyArrowPatch((4.8, 2.1), (5.2, 2.1), arrowstyle="-|>", mutation_scale=5, lw=0.6, color=COL["ink"]))
ax.add_patch(FancyArrowPatch((7.6, 1.4), (7.6, 0.9), arrowstyle="-|>", mutation_scale=5, lw=0.6, color=COL["ink"]))
fig.savefig(OUT + "fig_pipeline2.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig: mechanism (2 rows x 2 cols, two-column wide) ----------------
ztf = np.load("streams/fresh_tf.npz"); zcn = np.load("streams/fresh_cnn.npz")
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.25))
cases = [("transformer, constant LR", ztf["const|4000"], slice(25, 110))]
for k, (title, arr, sl) in enumerate(cases):
    x = np.log(np.maximum(arr, 1e-9)); x[arr <= 1e-9] = np.nan
    fl, ll = run(arr, **LIN, null="forecast", evidence="sr")
    ff, lf = run(arr, **FINAL, null="forecast", evidence="sr")
    fx, lx = run(arr, null="fixed", evidence="sr")
    ts = np.arange(len(arr))
    a = axs[2 * k]
    a.plot(ts[sl], x[sl], color="#333", lw=0.9, label=r"$x_t=\log C_t$")
    a.plot(ts[sl], fl[sl], color=COL["lin"], lw=0.9, ls="--", label="linear forecast")
    a.plot(ts[sl], ff[sl], color=COL["final"], lw=0.9, label="quadratic forecast")
    a.set_title(("(a) " if k == 0 else "(c) ") + title, fontsize=6.3); a.set_xlabel("step"); clean(a)
    if k == 0: a.legend(fontsize=5, frameon=False, loc="upper left")
    b = axs[2 * k + 1]
    thr = math.log(300 / 0.05)
    for lv, c, lab in ((lx, COL["fixed"], "fixed null"), (ll, COL["lin"], "innovation, linear"), (lf, COL["final"], "innovation, final")):
        b.plot(ts[sl], np.where(np.isfinite(lv[sl]), lv[sl], np.nan), color=c, lw=0.9, label=lab)
    b.axhline(thr, color=COL["ink"], lw=0.6, ls=":"); b.text(ts[sl][0] + 1, thr + 0.6, r"$\ln(T/\alpha)$", fontsize=5.5)
    b.set_title(("(b) " if k == 0 else "(d) ") + r"evidence $\ln M_t$", fontsize=6.3); b.set_xlabel("step"); clean(b)
    if k == 0: b.legend(fontsize=5, frameon=False, loc="upper left")
fig.tight_layout(pad=0.4, w_pad=0.6); fig.savefig(OUT + "fig_mechanism.pdf"); plt.close(fig)

# ---------------- Fig: attack signature ----------------
zd = np.load("streams/dev_cnn.npz")
fig, ax = plt.subplots(figsize=(3.5, 1.3)); ts = np.arange(120, 200)
for cond, c, lab in (("const", COL["benign"], "benign (const LR)"), ("lp", COL["atk"], "label poisoning"),
                     ("mft", COL["fixed"], "malicious FT"), ("gi", COL["final"], "gradient inversion")):
    A = np.log(np.maximum(np.array([zd[f"{cond}|{s}"] for s in range(10)]), 1e-9))[:, 120:200]
    m = np.median(A, 0); lo, hi = np.percentile(A, 25, 0), np.percentile(A, 75, 0)
    ax.plot(ts, m, color=c, lw=1.0, label=lab); ax.fill_between(ts, lo, hi, color=c, alpha=0.15, lw=0)
ax.axvline(150, color=COL["ink"], lw=0.6, ls="--"); ax.text(151, ax.get_ylim()[1] - 0.5, "onset", fontsize=5.8, va="top")
ax.set_xlabel("step"); ax.set_ylabel(r"$\log C_t$ (median, IQR)"); clean(ax); ax.legend(fontsize=5.3, frameon=False, loc="lower left")
fig.tight_layout(pad=0.4); fig.savefig(OUT + "fig_signature_old.pdf"); plt.close(fig)   # superseded by figs_v4.py (two-panel fig_signature.pdf)

# ---------------- Fig: ROC on fresh seeds ----------------
if os.path.exists("results/analysis_final.json"):
    R = json.load(open("results/analysis_final.json"))
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.55), sharey=True)
    for ax, (arch, title) in zip(axs, (("cnn", "small CNN"), ("tf", "tiny transformer"))):
        for det, c, lab in (("adhoc", COL["adhoc"], "ad hoc EWMA"), ("fixed_sr", COL["fixed"], "fixed-null SR"),
                            ("lin_sr", COL["lin"], "innovation, linear"), ("forecast_sr", COL["final"], "innovation, final")):
            f, t = R[arch][det]["roc"]; a = R[arch][det]["auroc"][0]
            ax.plot(f, t, color=c, lw=0.9, label=f"{lab} ({a:.2f})")
        ax.plot([0, 1], [0, 1], color=COL["ink"], lw=0.5, ls=":"); ax.set_title(title, fontsize=6.5)
        ax.set_xlabel("benign false-alarm rate"); clean(ax); ax.legend(fontsize=5.0, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1)
    axs[0].set_ylabel("detection rate")
    fig.tight_layout(pad=0.4); fig.savefig(OUT + "fig_roc.pdf"); plt.close(fig)
print("figs done")
