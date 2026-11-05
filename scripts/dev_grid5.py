import json, subprocess, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0,".")
from scripts.summarize_replay import summarize
from scripts.synthetic_null_table import streams
from scripts.replay_detectors import COMMON, FINAL
from src.monitor.innovation import InnovationEDetector, IEDConfig
FAMS=["gauss","lin_drift","quad_drift","rand_walk","sinus","skewed","heavy_t3","smooth_lownoise","level_shift5"]
BEN_REAL=["const","cosine","clipon"]
def job(a):
    fam,seed,ov,ev=a; x=streams(fam,np.random.default_rng(seed))
    d=InnovationEDetector(IEDConfig(**{**COMMON,**FINAL,**ov,"null":"forecast","evidence":ev}))
    for i,v in enumerate(x): d.update(i,float(v))
    return fam, d.first_crossing(6000.0 if ev=="sr" else 20.0) is not None
def stats(path,det,ov,benign):
    out="results/g5_tmp.json"
    subprocess.run([sys.executable,"scripts/replay_detectors.py",path,out,"--procs","8","--dets",det,"--ied",json.dumps(ov)],check=True,capture_output=True)
    import scripts.summarize_replay as sr
    d,runs=sr.load(out)
    fa=np.mean([r[det]["any"] for c in benign for r in runs[c].values()])
    atk=[c for c in runs if c not in benign]
    dt=np.mean([r[det]["post"] for c in atk for r in runs[c].values()])
    return float(fa),float(dt)
def main():
    rows=[]
    for ev,det in (("sr","forecast_sr"),("cumulative","forecast_cum")):
        for lmax in (0.5,1.0,2.0):
            for B in (4.0,6.0):
                ov=dict(bet="subgauss",sg_lmax=lmax,B=B); rec=dict(ov=ov,ev=ev)
                rec["cnn"]=stats("streams/dev_cnn.npz",det,ov,["const","cosine","curriculum","clipon"])
                rec["tf"]=stats("streams/dev_tf.npz",det,ov,["const","cosine","curriculum","clipon"])
                rec["mn"]=stats("streams/real_mnist_cal.npz",det,ov,BEN_REAL)
                with Pool(10) as p:
                    res=p.map(job,[(f,20000+i,ov,ev) for f in FAMS for i in range(60)])
                rec["syn"]={f:float(np.mean([v for ff,v in res if ff==f])) for f in FAMS}
                rows.append(rec)
                print(ev,lmax,B,"CNN FA/det=%.3f/%.3f TF=%.3f/%.3f MNcal=%.3f/%.3f | synth maxFA=%.3f shift5=%.3f"%(*rec["cnn"],*rec["tf"],*rec["mn"],max(v for k,v in rec["syn"].items() if k!="level_shift5"),rec["syn"]["level_shift5"]),flush=True)
    json.dump(rows,open("results/dev_grid5.json","w"))
if __name__=="__main__":
    main()
