"""Reproduce the local tables and figures. Requires NumPy and Matplotlib."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
CARDS = {"3050": ["0.8B", "2B", "4B"], "5060Ti": ["0.8B", "2B", "4B", "9B"]}
TASKS = ["GSM8K", "MBPP"]
STEPS = [(g, a, b) for g, models in CARDS.items() for a, b in zip(models, models[1:])]
raw = defaultdict(dict)
def read(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))

wall = {(r['task'], r['gpu'], r['model']):float(r['wall_w']) for r in read("measurements.csv")}
for r in read("per_request.csv"):
    key = r["task"], r["gpu"], r["model"]
    item = r["question"], int(r["repetition"])
    assert item not in raw[key]
    t, cpu, gpu = map(float, (r["latency_s"], r["cpu_j"], r["gpu_j"]))
    raw[key][item] = [gpu, cpu+gpu, wall[key]*t, t, int(r["output_tokens"]), int(r["correct"] or 0)]
X, means = {}, {}
for k, d in raw.items():
    assert len(d) == 300 and set(d) == set(raw[k[0], "3050", "2B"])
    assert set(d) == {(q,i) for q,_ in d for i in (1,2,3)}
    X[k] = np.array([d[i] for i in sorted(d)]).reshape(100,3,6)
    means[k] = X[k].mean(axis=(0,1))
    if k[0] == "GSM8K":
        assert not np.ptp(X[k][:,:,5],axis=1).any()
        assert not np.ptp(X[k][:,:,4],axis=1).any()
assert len(raw) == 21
for r in read("items.csv"):
    assert (r['question'], 1) in raw[r['task'], '3050', '2B']

def write(name, fields, rows):
    with (OUT / (name + ".csv")).open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)

stats, mult, pairs, contrast = [], [], [], []
idx = np.random.default_rng(42).integers(0,100,(10000,100))
def ci(x):
    return np.percentile(x,[2.5,97.5])
def avg(k):
    return X[k].mean(axis=1)
for task in TASKS + ["SQuAD"]:
    for g, models in CARDS.items():
        for m in models:
            k = task,g,m
            gpu,sw,ac,t,tok,ok = means[k]
            sd = X[k][:,:,1].mean(0).std(ddof=1)
            stats.append([*k,t,tok,tok/t,gpu,sw,sd,100*sd/sw,sw/tok,wall[k],ac,
                          (sw-gpu)/t,gpu/t,100*ok if task == "GSM8K" else "",
                          (avg(k)[:,4]==512).sum() if task=="GSM8K" else ""])
    for g,a,b in STEPS:
        s,l = (means[task,g,m] for m in (a,b))
        mult.append([task,g,a,b,*(l[:4]/s[:4]),(l[1]/l[4])/(s[1]/s[4])])
    if task not in TASKS:
        continue
    for j,label in enumerate(["GPU","CPU+GPU","Wall_est"]):
        ratios = []
        for g in CARDS:
            s,l = (X[task,g,m][:,:,j] for m in ("2B","4B"))
            ratios.append((l.mean()/s.mean(),l.mean(1)[idx].sum(1)/s.mean(1)[idx].sum(1),
                           np.divide.outer(l.mean(0),s.mean(0))))
        (a,ba,ra),(b,bb,rb) = ratios
        # Cross every run mean in the numerator with every denominator run mean.
        contrast.append([task,label,a,b,a/b,*ci(ba/bb),ra.min()/rb.max(),ra.max()/rb.min()])
for g, models in CARDS.items():
    for i,b in enumerate(models):
        for a in models[:i]:
            s,l = (avg(("GSM8K",g,m)) for m in (a,b))
            ok,win = s[:,5].astype(bool),l[:,5].astype(bool)
            for name,mask in [("small_correct",ok),("both_correct",ok & win)]:
                delta = (l[:,:3]-s[:,:3])*mask[:,None]
                sums = delta.sum(0)
                pct = 100*sums/l[:,:3].sum(0)
                boot = 100*delta[:,1][idx].sum(1)/l[:,1][idx].sum(1)
                pairs.append([g,a,b,name,mask.sum(),(ok & ~win).sum(),(win & ~ok).sum(),
                              *(sums/1000),*pct,*ci(boot),100*sums[0]/sums[1]])
write("conditions","task card model seconds tokens tokens_s gpu_j combined_j sd_j cv_pct j_token plug_w wall_est_j cpu_equiv_w gpu_equiv_w gsm_accuracy_pct gsm_at_cap",stats)
write("multipliers","task card smaller larger GPU combined wall_est latency combined_per_token",mult)
write("contrast","task boundary M3050 M5060Ti ratio ci_low ci_high run_min run_max",contrast)
write("paired","card smaller larger set n small_only large_only GPU_kJ combined_kJ wall_est_kJ GPU_pct combined_pct wall_est_pct ci_low ci_high GPU_fraction_pct",pairs)

# Change only the mean CPU power of 2B on 3050. Hold the remaining logs fixed.
checks=[]
for task in TASKS:
    s,l=means[task,"3050","2B"],means[task,"3050","4B"]
    u,v=means[task,"5060Ti","2B"],means[task,"5060Ti","4B"]
    alt_power=(u[1]-u[0])/u[3]
    target=v[1]/u[1]
    checks.append([task,alt_power,l[1]/(s[0]+alt_power*s[3]),target,(l[1]/target-s[0])/s[3]])
write("sensitivity","task substitute_w adjusted_multiplier M5060Ti equality_w",checks)

# Fixed choices and matched comparisons. All energy costs include failures.
costs, choices, outcomes = [], [], []
for g,models in CARDS.items():
    for j,b in enumerate(models):
        l = avg(("GSM8K",g,b))
        le,win = l[:,1],l[:,5].astype(bool)
        k = means["GSM8K",g,b]
        costs.append([g,b,int(win.sum()),le.mean(),le.sum()/1000,
                      le.sum()/1000/win.sum(),100*le[~win].sum()/le.sum(),
                      k[3],k[4],k[1]/k[4],k[2],k[0]])
        for a in models[:j]:
            s = avg(("GSM8K",g,a))
            se,ok = s[:,1],s[:,5].astype(bool)
            d = le-se
            both, gain, loss, neither = ok & win, ~ok & win, ok & ~win, ~ok & ~win
            groups = (both,gain,loss,neither)
            net = win.astype(int)-ok.astype(int)
            assert sum(z.sum() for z in groups)==100 and net.sum()>0
            extra = np.array([d[z].sum() for z in groups])
            assert np.isclose(extra.sum(),d.sum())
            same = 100*d[both].sum()/le[both].sum()
            def sample_sum(x):
                return x[idx].sum(1)
            def pct_ci(num,den):
                return ci(100*sample_sum(num)/sample_sum(den))
            choices.append([g,a,b,100*d.sum()/le.sum(),*pct_ci(d,le),
                            net.sum(),*ci(sample_sum(net)),d.sum()/1000,d.sum()/1000/net.sum(),
                            both.sum(),se[both].mean(),le[both].mean(),same,*pct_ci(d*both,le*both),
                            (d[both]<0).sum(),*pct_ci(d*both,d),100*(1-s[:,2].sum()/l[:,2].sum())])
            for label,mask,inc in zip(["both","large_only","small_only","neither"],groups,extra):
                outcomes.append([g,a,b,label,mask.sum(),inc/1000,100*inc/d.sum(),
                                 (mask & (s[:,4]==512)).sum(),(mask & (l[:,4]==512)).sum()])
write("costs","card model correct J_per_item total_kJ kJ_per_correct failed_pct seconds tokens J_per_token wall_est_J GPU_J",costs)
write("choices","card smaller larger saving_pct saving_lo saving_hi net net_lo net_hi extra_kJ kJ_per_net both small_J_both large_J_both saving_both_pct both_lo both_hi small_uses_more_both share_extra_both_lo share_extra_both_hi wall_est_saving_pct",choices)
write("outcomes","card smaller larger group count extra_kJ pct_of_extra small_at_cap large_at_cap",outcomes)

plt.rcParams.update({"font.family":["Times New Roman","STIXGeneral"],"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                     "text.color":"#192C3D","axes.labelcolor":"#192C3D","axes.axisbelow":True})
fig,ax=plt.subplots(figsize=(3.45,2.9),layout="constrained")
for g,c,marker in [('3050','#AC481C','s'),('5060Ti','#155781','o')]:
    rows=[r for r in costs if r[0]==g]
    x,y=zip(*[(r[3]/1000,r[2]) for r in rows])
    ax.plot(x,y,color=c,marker=marker,markersize=4.5,lw=1.15,label='RTX '+g.replace('Ti',' Ti'))
    shifts=[(4,-8),(2,6),(-4,-11)] if g=='3050' else [(0,8),(-13,-11),(2,6),(-13,6)]
    for r,dx,dy in zip(rows,x,y):
        ax.annotate(r[1],(dx,dy),xytext=shifts.pop(0),textcoords="offset points",color=c,fontsize=7.5,
                    ha="right" if g=="5060Ti" and r[1]=="0.8B" else "left")
ax.set(xlim=(-0.3,5.1),ylim=(35,101),xticks=range(6),yticks=range(40,101,10),
       xlabel="CPU + GPU energy per question (kJ)",ylabel="Correct answers out of 100")
ax.grid(color='#DBE1E4',lw=.5)
ax.tick_params(length=0)
ax.legend(frameon=True,facecolor='white',edgecolor='none',framealpha=1,loc='lower right',fontsize=7)
fig.savefig(OUT/'tradeoff.pdf')
plt.close(fig)
fig,ax=plt.subplots(figsize=(7,2.75),layout="constrained")
colors=['#154A6D','#B14C1C','#69A59D','#CFD6DD']
labels=['Both correct','Larger only','Smaller only','Neither correct']
for i,(g,a,b) in enumerate(STEPS):
    rows=[r for r in outcomes if tuple(r[:3])==(g,a,b)]
    base=0
    for j,r in enumerate(rows):
        width=r[6]
        ax.barh(i,width,left=base,height=.63,color=colors[j],edgecolor='white',linewidth=.7,
                label=labels[j] if i==0 else None)
        ax.text(base+width/2,i,f"{width:.1f}",ha='center',va='center',
                color="white" if j<2 else "#102A36",fontsize=7.3)
        base+=width
    ax.text(102,i,f"{sum(r[5] for r in rows):.1f} kJ",va="center",fontsize=7.5)
ax.set(yticks=range(5),yticklabels=[f"RTX {g.replace('Ti',' Ti')}    {a} → {b}" for g,a,b in STEPS],
       xticks=range(0,101,20),xlim=(0,118),ylim=(4.5,-.5),xlabel="Share of the additional CPU + GPU energy (%)")
ax.grid(axis='x',color='#E1E6E9',lw=.55)
ax.tick_params(length=0)
ax.legend(loc="lower center",bbox_to_anchor=(.45,1),ncol=4,frameon=False,fontsize=7.8,handlelength=1.15)
fig.savefig(OUT/'decomposition.pdf')
plt.close(fig)

# Compare total 2B-to-4B differences, taking one of three runs for each configuration.
by_card = []
for card in CARDS:
    small, large = (X["GSM8K",card,m][:,:,1] for m in ("2B","4B"))
    by_card.append(np.subtract.outer(large.sum(0),small.sum(0))/1000)
run_ratios=np.divide.outer(*by_card).flatten()
write("extra_by_run","mean_ratio min_ratio max_ratio combinations",
      [[by_card[0].mean()/by_card[1].mean(),run_ratios.min(),run_ratios.max(),len(run_ratios)]])

# Post hoc sensitivity check, on a different subset for each comparison.
trimmed,exceptions=[],[]
for g,a,b in STEPS:
    s,l=(avg(("GSM8K",g,m)) for m in (a,b))
    keep=(s[:,4]<512)&(l[:,4]<512)
    trimmed.append([g,a,b,keep.sum(),int(s[keep,5].sum()),int(l[keep,5].sum()),
                    100*(1-s[keep,1].sum()/l[keep,1].sum())])
    ids=sorted({q for q,_ in raw["GSM8K",g,a]})
    for i in np.flatnonzero((s[:,5]==1)&(l[:,5]==1)&(s[:,1]>l[:,1])):
        exceptions.append([g,a,b,ids[i],s[i,4],l[i,4],s[i,1],l[i,1]])
write("below_limit","card smaller larger retained correct_small correct_large saving_pct",trimmed)
write("exceptions","card smaller larger question tokens_small tokens_large J_small J_large",exceptions)
