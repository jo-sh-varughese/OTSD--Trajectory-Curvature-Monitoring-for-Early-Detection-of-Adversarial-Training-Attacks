import json, subprocess, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0,".")
from scripts.summarize_replay import summarize
from scripts.synthetic_null_table import streams
from scripts.replay_detectors import COMMON, FINAL
from src.monitor.innovation import InnovationEDetector, IEDConfig
FAMS=["gauss","lin_drift","quad_drift","rand_walk","sinus","skewed","heavy_t3","smooth_lownoise","level_shift5"]
def job(a):
    fam,seed,gap=a; x=streams(fam,np.random.default_rng(seed))
    d=InnovationEDetector(IEDConfig(**{**COMMON,**FINAL,"gap":gap,"null":"forecast","evidence":"sr"}))
    for i,v in enumerate(x): d.update(i,float(v))
    return fam, d.first_crossing(300/0.05) is not None
def main():
    rows={}
    for gap in (0,5,10,20,30):
        rec={}
        for name,path in (("cnn","streams/dev_cnn.npz"),("tf","streams/dev_tf.npz")):
            out=f"results/g4_{name}.json"
            subprocess.run([sys.executable,"scripts/replay_detectors.py",path,out,"--procs","10","--dets","forecast_sr","--ied",json.dumps({"gap":gap})],check=True,capture_output=True)
            d,S=summarize(out); r=S["forecast_sr"]
            rec[name]=dict(fa=r["benign_pooled"][0]/r["benign_pooled"][1],
                           det=float(np.mean([r["attack"][c]["det"]/r["attack"][c]["n"] for c in r["attack"]])),
                           auc=float(np.mean(list(r["auroc"].values()))))
        with Pool(10) as p:
            res=p.map(job,[(f,20000+i,gap) for f in FAMS for i in range(60)])
        syn={f:float(np.mean([v for ff,v in res if ff==f])) for f in FAMS}
        rec["syn"]=syn; rows[gap]=rec
        print(gap,"CNN FA=%.3f det=%.3f | TF FA=%.3f det=%.3f | synth maxFA(null)=%.3f shift5 power=%.3f"%(rec["cnn"]["fa"],rec["cnn"]["det"],rec["tf"]["fa"],rec["tf"]["det"],max(v for k,v in syn.items() if k!="level_shift5"),syn["level_shift5"]),flush=True)
    json.dump(rows,open("results/dev_grid4.json","w"))


if __name__ == "__main__":
    main()
