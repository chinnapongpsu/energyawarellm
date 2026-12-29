"""Compare the charges and answers of two hosted models. Writes results/hosted_cost.csv."""
import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
out = root/'results'
out.mkdir(exist_ok=True)
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def write(name, rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

rows=read(root/'data'/'hosted.csv')
assert len(rows)==len({r['id'] for r in rows})==2919
assert sum(int(r['pilot']) for r in rows)==19 and sum(int(r['duplicate']) for r in rows)==1
groups=['gsm8k','math5','mmlu','mmlu_pro']
assert set(groups)=={r['task'] for r in rows}
def summarize(task,items):
    field=lambda k:np.array([float(r[k]) for r in items])
    s,l=field('small_correct'),field('large_correct')
    a,b=field('small_cost'),field('large_cost')
    assert (a>=0).all() and (b>=0).all() and np.isfinite(a+b).all()
    diff=b-a
    n=len(s)
    gain=int(sum(l-s))
    assert gain>0
    stats=dict(task=task,n=n,small_correct=int(s.sum()),large_correct=int(l.sum()),
               net=gain,small_cost=a.sum(),large_cost=b.sum(),extra_cost=diff.sum(),
               saving_pct=100*(1-a.sum()/b.sum()),cost_per_net=diff.sum()/gain)
    for i,j,name in [(1,1,'both'),(0,1,'large_only'),(1,0,'small_only'),(0,0,'neither')]:
        mask=(s==i)&(l==j)
        stats[name]=int(mask.sum())
        stats[name+'_extra']=diff[mask].sum()
    stats['both_pct']=100*stats['both_extra']/stats['extra_cost']
    # Resample paired identifiers within each task to keep the observed mix.
    rng=np.random.default_rng(42)
    nets=np.zeros(10000)
    for k in groups:
        x=(l-s)[[r['task']==k for r in items]]
        if x.size:
            for j in range(0,len(nets),250):
                nets[j:j+250]+=rng.choice(x,(250,len(x))).sum(1)
    stats['net_lo'],stats['net_hi']=np.percentile(nets,[2.5,97.5])
    return stats
host=[summarize(k,[r for r in rows if r['task']==k]) for k in groups]
host.append(summarize('all',rows))
host.append(summarize('exclude_pilot_and_duplicates',[r for r in rows if r['pilot']==r['duplicate']=='0']))
write('hosted_cost',host)
