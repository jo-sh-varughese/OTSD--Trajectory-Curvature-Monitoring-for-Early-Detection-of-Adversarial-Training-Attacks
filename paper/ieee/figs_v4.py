"""figs_v4.py -- onset figure (dev streams only): (a) log curvature score around onset, (b) innovation |z| of log(loss+eps).
Writes paper/ieee/fig_signature.pdf. Run from repo root."""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.power_menu import channel_series, offset_input, CH

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
COL = {"const": "#009E73", "lp": "#CC79A7", "mft": "#D55E00", "gi": "#0072B2"}
LAB = {"const": "benign", "lp": "label poisoning", "mft": "malicious FT", "gi": "gradient inversion"}
z = np.load("streams_m/dev_cnn.npz")
ci, li = CH.index("curv"), CH.index("loss")
ts = np.arange(125, 195)
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.3))
for cond in ("const", "lp", "mft", "gi"):
    C, Z = [], []
    for s in range(100, 110):
        x = z[f"{cond}|{s}"]
        c = np.log(np.maximum(x[:, ci], 1e-9)); c[x[:, ci] <= 0] = np.nan
        C.append(c[125:195])
        st, zz = channel_series(offset_input(x[:, li]))["maxz"]
        full = np.full(300, np.nan); full[st] = zz; Z.append(full[125:195])
    C, Zm = np.array(C), np.array(Z)
    m = np.nanmedian(C, 0); lo, hi = np.nanpercentile(C, 25, 0), np.nanpercentile(C, 75, 0)
    axs[0].plot(ts, m, color=COL[cond], lw=0.9, label=LAB[cond]); axs[0].fill_between(ts, lo, hi, color=COL[cond], alpha=0.12, lw=0)
    axs[1].plot(ts, np.nanmedian(Zm, 0), color=COL[cond], lw=0.9)
axs[1].set_yscale("log")
for ax, t in zip(axs, (r"(a) $\log$ curvature score", r"(b) loss innovation $|z_t|$")):
    ax.axvline(150, color="#222", lw=0.5, ls="--"); ax.set_title(t, fontsize=6.5); ax.set_xlabel("step", fontsize=6)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(width=0.5, length=2, labelsize=5.5)
axs[0].legend(fontsize=4.6, frameon=False, loc="lower left")
fig.tight_layout(pad=0.3)
fig.savefig("paper/ieee/fig_signature.pdf")
print("fig_signature (two panels) done")
