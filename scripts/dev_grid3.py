import json, subprocess, sys, numpy as np
sys.path.insert(0,".")
from scripts.summarize_replay import summarize
grid=[dict(poly=p,incr_floor=f,fit_window=w,gap=0) for p in (1,2) for f in (0.0,1.0,2.0) for w in (20,30,40)]
rows=[]
for ov in grid:
    rec={}
    for name,path in (("cnn","streams/dev_cnn.npz"),("tf","streams/dev_tf.npz")):
        out=f"results/g3_{name}.json"
        subprocess.run([sys.executable,"scripts/replay_detectors.py",path,out,"--procs","8","--dets","forecast_sr","--ied",json.dumps(ov)],check=True,capture_output=True)
        d,S=summarize(out); r=S["forecast_sr"]
        fa=r["benign_pooled"][0]/r["benign_pooled"][1]
        det=np.mean([r["attack"][c]["det"]/r["attack"][c]["n"] for c in r["attack"]])
        au=np.mean(list(r["auroc"].values()))
        rec[name]=(fa,det,au)
    rows.append((ov,rec))
    print(ov," CNN FA=%.3f det=%.3f auc=%.3f | TF FA=%.3f det=%.3f auc=%.3f"%(*rec["cnn"],*rec["tf"]),flush=True)
json.dump(rows,open("results/dev_grid3.json","w"))
