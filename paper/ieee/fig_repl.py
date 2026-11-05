import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta
plt.rcParams.update({"font.family":"serif","font.size":7,"axes.linewidth":0.6,"pdf.fonttype":42})
d=json.load(open("results_unified.json")); N=50
def cp(k,n,a=0.05):
    return (0 if k==0 else beta.ppf(a/2,k,n-k+1), 1 if k==n else beta.ppf(1-a/2,k+1,n-k))
names=[("single","Single null","#D55E00","o"),("restart30","Restart 30","#009E73","s"),("restart15","Restart 15","#CC79A7","^"),
       ("multiscale","Multi-scale","#56B4E9","D"),("drift","Drift allow.","#E69F00","v"),("reweighted","Reweighted","#0072B2","P")]
fig,ax=plt.subplots(figsize=(3.5,2.4))
for k,l,c,m in names:
    x=sum(r[k]["a05"] for r in d["constant_lr"]); y=sum(r[k]["a05"] for r in d["lr_warmup_decay"])
    xl,xh=cp(x,N); yl,yh=cp(y,N)
    ax.errorbar(x/N,y/N,xerr=[[x/N-xl],[xh-x/N]],yerr=[[y/N-yl],[yh-y/N]],fmt=m,color=c,ms=4.5,lw=0.7,capsize=1.5,label=l)
ax.axvline(0.05,color="#222",lw=0.6,ls="--"); ax.text(0.06,0.06,r"nominal $\alpha=0.05$",fontsize=6)
ax.set_xlabel(r"Benign-control alarm rate at $\alpha=0.05$ (lower is better)"); ax.set_ylabel("Confound detection rate\n(higher is better)")
ax.set_xlim(-0.03,0.75); ax.set_ylim(-0.05,1.08)
ax.spines[["top","right"]].set_visible(False); ax.tick_params(width=0.5,length=2,labelsize=6)
ax.legend(fontsize=5.8,frameon=False,loc="center right",bbox_to_anchor=(1.0,0.45))
fig.tight_layout(pad=0.4); fig.savefig("fig_repl.pdf"); print("ok")
