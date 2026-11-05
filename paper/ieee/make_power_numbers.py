"""make_power_numbers.py -- emit tab_power2.tex and numbers.tex (LaTeX macros) from results/power_final_{cnn,tf,mnist}.json.
Run from repo root after scripts/final_power_eval.py has produced the three JSON files."""
import json, os
import numpy as np

OUT = "paper/ieee/"
DS = {"cnn": "Cnn", "tf": "Tf", "mnist": "Mn"}
RES = {k: json.load(open(f"results/power_final_{k}.json")) for k in DS if os.path.exists(f"results/power_final_{k}.json")}
CFG = {"CIS": ("cis", r"\textbf{Calibrated innovation scan (ours)}"),
       "B1_raw_maxz": ("bRawMaxz", "Raw scan, no forecaster"),
       "B2_raw_cusum": ("bRawCusum", "Raw CUSUM, no forecaster"),
       "A1_maxz_plainlog": ("aPlain", "Innovation scan, plain log"),
       "A2_ewma": ("aEwma", "Innovation EWMA chart"),
       "A2_cusum": ("aCusum", "Innovation CUSUM chart"),
       "D_gnorm_maxz": ("dGnorm", "Innovation scan, gradient norm"),
       "G_sr_loss": ("gLoss", "SR e-detector on loss, calibrated"),
       "C_sr_curv": ("cCurv", "SR e-detector on curvature, calibrated")}
ORDER = ["CIS", "B1_raw_maxz", "B2_raw_cusum", "A1_maxz_plainlog", "A2_ewma", "A2_cusum", "D_gnorm_maxz", "G_sr_loss", "C_sr_curv"]
ATK = {"lp": "Lp", "gi": "Gi", "mft": "Mft", "lp_cos": "LpCos", "gi_cos": "GiCos", "mft_cos": "MftCos"}


def pct(k, n):
    return f"{100.0 * k / n:.0f}"


def frac(t):
    return f"{t[0]}/{t[1]}"


macros = []
def M(name, val):
    macros.append(r"\newcommand{\%s}{%s}" % (name, val))


for d, D in DS.items():
    if d not in RES:
        continue
    for cfg, (p, _) in CFG.items():
        r = RES[d][cfg]; a5, a10 = r["0.05"], r["0.1"]
        M(f"{p}{D}Fa", frac(a5["fa"])); M(f"{p}{D}FaPct", pct(*a5["fa"][:2]))
        M(f"{p}{D}Det", frac(a5["det"])); M(f"{p}{D}DetPct", pct(*a5["det"][:2]))
        M(f"{p}{D}DetLo", f"{100 * a5['det'][2][0]:.0f}"); M(f"{p}{D}DetHi", f"{100 * a5['det'][2][1]:.0f}")
        M(f"{p}{D}FaTen", pct(*a10["fa"][:2])); M(f"{p}{D}DetTen", pct(*a10["det"][:2]))
        M(f"{p}{D}Auc", f"{r['auroc'][0]:.2f}"); M(f"{p}{D}AucLo", f"{r['auroc'][1]:.2f}"); M(f"{p}{D}AucHi", f"{r['auroc'][2]:.2f}")
        if "guaranteed" in r:
            M(f"{p}{D}GuarFa", frac(r["guaranteed"]["fa"])); M(f"{p}{D}GuarDet", frac(r["guaranteed"]["det"]))
    c = RES[d]["CIS"]["0.05"]
    for a, A in ATK.items():
        M(f"cis{D}{A}", f"{c['det_by'][a]}/{c['n_by'][a]}")
    k = sum(c["det_by"][a] for a in ("lp", "mft", "lp_cos", "mft_cos")); n = sum(c["n_by"][a] for a in ("lp", "mft", "lp_cos", "mft_cos"))
    M(f"cis{D}LpMft", f"{k}/{n}"); M(f"cis{D}LpMftPct", pct(k, n))
    k = sum(c["det_by"][a] for a in ("gi", "gi_cos")); n = sum(c["n_by"][a] for a in ("gi", "gi_cos"))
    M(f"cis{D}GiAll", f"{k}/{n}")
    for nm, conds in (("LpAll", ("lp", "lp_cos")), ("MftAll", ("mft", "mft_cos"))):
        k = sum(c["det_by"][a] for a in conds); n = sum(c["n_by"][a] for a in conds)
        M(f"cis{D}{nm}", f"{k}/{n}"); M(f"cis{D}{nm}Pct", pct(k, n))
    lat = np.array(c["lat"]) if c["lat"] else np.array([0])
    M(f"cis{D}LatMed", f"{np.median(lat):.0f}"); M(f"cis{D}LatNinety", f"{np.percentile(lat, 90):.0f}")
    M(f"cis{D}LatMax", f"{lat.max():.0f}"); M(f"cis{D}Pre", str(c["pre"]))

open(OUT + "numbers.tex", "w").write("\n".join(macros) + "\n")

# ---- table: per dataset FA / Det / AUROC at alpha = 0.05
rows = []
for cfg in ORDER:
    cells = []
    for d in DS:
        if d not in RES:
            cells += ["--"] * 3; continue
        r = RES[d][cfg]
        cells += [frac(r["0.05"]["fa"]), frac(r["0.05"]["det"]), f"{r['auroc'][0]:.2f}"]
    rows.append(f"{CFG[cfg][1]} & " + " & ".join(cells) + r" \\")
for cfg in ("G_sr_loss", "C_sr_curv"):
    cells = []
    for d in DS:
        if d not in RES:
            cells += ["--"] * 3; continue
        g = RES[d][cfg]["guaranteed"]
        cells += [frac(g["fa"]), frac(g["det"]), "--"]
    name = CFG[cfg][1].replace("calibrated", "guaranteed threshold")
    rows.append(f"{name} & " + " & ".join(cells) + r" \\")
tex = [r"\begin{tabular}{lccc|ccc|ccc}", r"\toprule",
       r"& \multicolumn{3}{c|}{CNN} & \multicolumn{3}{c|}{Transformer} & \multicolumn{3}{c}{MNIST} \\",
       r"Detector & FA & Det. & AUROC & FA & Det. & AUROC & FA & Det. & AUROC \\", r"\midrule"] + rows[:len(ORDER)] + [r"\midrule"] + rows[len(ORDER):] + [r"\bottomrule", r"\end{tabular}"]
open(OUT + "tab_power2.tex", "w").write("\n".join(tex) + "\n")
print("wrote numbers.tex (%d macros) and tab_power2.tex" % len(macros))
