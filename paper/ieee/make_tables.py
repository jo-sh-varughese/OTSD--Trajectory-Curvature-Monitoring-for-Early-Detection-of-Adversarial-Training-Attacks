"""make_tables.py -- emit complete LaTeX tabulars straight from result JSON (no hand transcription).
Run from repo root: python paper/ieee/make_tables.py
"""
import json, os

OUT = "paper/ieee/"
NAMES = {"adhoc": "Ad hoc EWMA", "single_K7": r"Single e-process$^\dagger$", "fixed_cum": "Fixed null, cumulative",
         "fixed_sr": "Fixed null, SR", "lin_cum": "Innovation (linear), cum.", "lin_sr": "Innovation (linear), SR",
         "forecast_cum": r"\textbf{Innovation, cumulative}", "forecast_sr": r"\textbf{Innovation, SR}",
         "spc_ewma_res": "Residual EWMA chart", "spc_cusum_res": "Residual CUSUM chart",
         "spc_ph_res": "Residual Page--Hinkley", "spc_cusum_raw": "Raw-score CUSUM chart"}
ORDER = ["adhoc", "single_K7", "fixed_cum", "fixed_sr", "lin_cum", "lin_sr", "forecast_cum", "forecast_sr"]
ORDER_POWER = ["adhoc", "single_K7", "fixed_cum", "fixed_sr", "spc_cusum_raw", "spc_ewma_res", "spc_cusum_res",
               "spc_ph_res", "lin_cum", "lin_sr", "forecast_cum", "forecast_sr"]
EOL = r" \\"


def wrap(name, colspec, header_lines, body_rows):
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule"] + header_lines + [r"\midrule"] + body_rows + \
            [r"\bottomrule", r"\end{tabular}"]
    with open(OUT + name, "w") as f:
        f.write("\n".join(lines) + "\n")


def ci(c):
    return f"[{c[0]:.2f},{c[1]:.2f}]"


def frac(k, n, c=None):
    return f"{k}/{n}" + (f" {ci(c)}" if c else "")


A = json.load(open("results/analysis_final.json"))
M = json.load(open("results/analysis_mnist.json")) if os.path.exists("results/analysis_mnist.json") else None
C = json.load(open("results/analysis_cifar.json")) if os.path.exists("results/analysis_cifar.json") else None

# ---- benign false alarms (model-based thresholds)
rows = []
for d in ORDER:
    cnn, tf = A["cnn"][d]["model_fa"], A["tf"][d]["model_fa"]
    cells = [frac(cnn[0], cnn[1], cnn[2]), frac(tf[0], tf[1], tf[2])]
    cells.append(frac(M[d]["model_fa"][0], M[d]["model_fa"][1], M[d]["model_fa"][2]) if M else "--")
    cells.append(frac(C[d]["model_fa"][0], C[d]["model_fa"][1]) if C else "--")
    rows.append(f"{NAMES[d]} & " + " & ".join(cells) + EOL)
wrap("tab_fa.tex", "lcccc", [r"Detector & CNN & Transformer & MNIST & CIFAR-10" + EOL], rows)

# ---- power / ranking
rows = []
for d in ORDER_POWER:
    cells = []
    for a in ("cnn", "tf"):
        r = A[a][d]
        c5 = r["conf_0.05"]
        cells += [frac(c5["fa"][0], c5["fa"][1]), frac(c5["det"][0], c5["det"][1]), f"{r['auroc'][0]:.2f}"]
    rows.append(f"{NAMES[d]} & " + " & ".join(cells) + EOL)
wrap("tab_power.tex", "lccc|ccc",
     [r"& \multicolumn{3}{c|}{CNN} & \multicolumn{3}{c}{Transformer}" + EOL,
      r"Detector & FA & Det. & AUROC & FA & Det. & AUROC" + EOL],
     rows)

# ---- synthetic nulls
S = json.load(open("results/synthetic_null.json"))
n = S["runs"]
fams = [("gauss", "Gaussian"), ("lin_drift", r"Linear drift (6$\sigma$)"), ("quad_drift", r"Accelerating drift (8$\sigma$)"),
        ("rand_walk", "Random-walk level"), ("sinus", "Sinusoidal level"), ("skewed", "Skewed (gamma) noise"),
        ("heavy_t3", r"Heavy-tailed ($t_3$) noise"), ("smooth_lownoise", "Smooth, near-noiseless curve"),
        ("level_shift", r"Persistent 3$\sigma$ shift$^\ddagger$"), ("level_shift5", r"Persistent 5$\sigma$ shift$^\ddagger$")]
cols = ["fixed_cum", "fixed_sr", "lin_cum", "lin_sr", "forecast_cum", "forecast_sr"]
rows = []
for f, nm in fams:
    rows.append(f"{nm} & " + " & ".join(f"{S['res'][f][c] / n:.3f}" for c in cols) + EOL)
    if f == "smooth_lownoise":
        rows.append(r"\midrule")
wrap("tab_syn.tex", "lcccccc",
     [r"& \multicolumn{2}{c}{Fixed null} & \multicolumn{2}{c}{Innov.\ (linear)} & \multicolumn{2}{c}{Innovation}" + EOL,
      r"Stream & cum. & SR & cum. & SR & cum. & SR" + EOL], rows)

# ---- real data
rows = []
for d in ORDER:
    cells = []
    for R in (M, C):
        if R is None:
            cells += ["--"] * 3
            continue
        r = R[d]
        cells += [frac(r["model_fa"][0], r["model_fa"][1]), frac(r["model_det"][0], r["model_det"][1]),
                  f"{r['auroc'][0]:.2f}"]
    rows.append(f"{NAMES[d]} & " + " & ".join(cells) + EOL)
wrap("tab_real.tex", "lccc|ccc",
     [r"& \multicolumn{3}{c|}{MNIST} & \multicolumn{3}{c}{CIFAR-10}" + EOL,
      r"Detector & FA & Det & AUROC & FA & Det & AUROC" + EOL], rows)
print("tables written")
