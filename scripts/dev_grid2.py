import json, subprocess, sys, itertools, numpy as np
sys.path.insert(0,".")
from scripts.summarize_replay import summarize
grid = [dict(fit_window=w, gap=g, B=3.0, rho2=r) for w in (10,20,40) for g in (0,5,10) for r in (10.0,100.0)]
rows=[]
for ov in grid:
    out="results/grid_tmp.json"
    subprocess.run([sys.executable,"scripts/replay_detectors.py","streams/dev_cnn.npz",out,"--procs","8","--dets","forecast_sr","--ied",json.dumps(ov)],check=True,capture_output=True)
    d,S=summarize(out); r=S["forecast_sr"]
    fa=r["benign_pooled"][0]/r["benign_pooled"][1]
    det=np.mean([r["attack"][c]["det"]/r["attack"][c]["n"] for c in r["attack"]])
    pre=np.mean([r["attack"][c]["pre"]/r["attack"][c]["n"] for c in r["attack"]])
    au=np.mean(list(r["auroc"].values()))
    rows.append((ov,fa,pre,det,au)); print(ov,"FA=%.3f pre=%.3f det=%.3f auroc=%.3f"%(fa,pre,det,au),flush=True)
json.dump(rows,open("results/dev_grid2.json","w"))
