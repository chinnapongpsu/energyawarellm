"""Two retrospective routing tests on logged GSM8K requests. No inference API calls."""
from collections import defaultdict
from pathlib import Path
import csv,json
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
LOCAL=ROOT.parents[1]/"energy_measurement"/"data"
def read(name):
    folder=LOCAL if name in ("per_request.csv","items.csv") else ROOT/"data"
    with (folder/name).open() as f:
        return list(csv.DictReader(f))
def write(name,fields,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)

features=read("features.csv")
ids=np.array([r["question"] for r in features])
assert len(ids)==len(set(ids))==100 and list(ids)==sorted(ids)
Z=np.load(ROOT/"data/bert_mean.npy").astype(float)
assert Z.shape==(100,768) and np.isfinite(Z).all()
counts=np.array([[int(r[k]) for k in ("words","numbers","punctuation")] for r in features])
records=defaultdict(list)
for r in read("per_request.csv"):
    if r["task"]=="GSM8K":
        records[r["gpu"],r["model"],r["question"]].append([int(r["correct"]),float(r["cpu_j"])+float(r["gpu_j"])])
def get(g,m):
    X=np.array([records[g,m,q] for q in ids])
    assert X.shape==(100,3,2) and np.all(X[:,:,0]==X[:,0:1,0])
    return X.mean(1).T

with (ROOT.parent/"data/routing_scores.jsonl").open() as f:
    hosted={r["id"]:r for r in map(json.loads,f)}
matched=np.array([i for i,r in enumerate(features) if r["hosted_id"]])
assert len(matched)==len(set(features[i]['hosted_id'] for i in matched))==98
original={r['question']:r['original_id'] for r in read("items.csv") if r['task']=="GSM8K"}
for i in matched:
    assert features[i]['hosted_id']=='gsm8k-'+original[ids[i]]
    assert hosted[features[i]['hosted_id']]['benchmark']=='gsm8k'
steps=[("3050","0.8B","2B"),("3050","2B","4B"),("5060Ti","0.8B","2B"),
       ("5060Ti","2B","4B"),("5060Ti","4B","9B")]
summary,details,per_repeat=[],[],[]
# Stable tie break by local identifier. Each block contains only held-out prompts.
def ranks(values):
    return np.argsort(np.argsort(-values,kind="stable"),kind="stable")+1

def evaluate(mode,g,a,b,method,index,routes,quota,aucs=None):
    y,e=get(g,a); z,h=get(g,b)
    y,e,z,h=[v[index] for v in (y,e,z,h)]
    assert np.allclose(routes.sum(1),quota)
    chosen=z+routes*(y-z)
    energy=h+routes*(e-h)
    correct=chosen.sum(1)
    saved=100*(1-energy.sum(1)/h.sum())
    n=len(index)
    # Expected outcome of uniform routing with exactly the same small-model quota.
    gain=(chosen-z-quota/n*(y-z)).mean(0)
    samples=np.random.default_rng(42).integers(n,size=(10000,n))
    lo,hi=np.percentile(gain[samples].mean(1)*100,[2.5,97.5])
    summary.append([mode,g,a,b,n,method,quota,correct.mean(),correct.min(),correct.max(),
                    100*correct.mean()/n,energy.mean(),saved.mean(),saved.min(),saved.max(),
                    gain.mean()*100,lo,hi,np.mean(aucs) if aucs else "",
                    (routes*(y>z)).sum(1).mean(),(routes*(y<z)).sum(1).mean()])
    if mode=="local" and len(routes)>1:
        for i in range(len(routes)):
            per_repeat.append([g,a,b,method,quota,42+i,correct[i],energy[i].mean(),saved[i]])
with threadpool_limits(limits=1):
    for g,a,b in steps:
        y,e=get(g,a)
        for mode,index,quotas in (("transfer",matched,[49]),("local",np.arange(100),[25,50,75])):
            n=len(index)
            for method,k in [('large',0),('small',n)]+[('random',k) for k in quotas]:
                evaluate(mode,g,a,b,method,index,np.full((1,n),k/n),k)
            if mode=="transfer":
                for method in ["bert","surface","tfidf"]:
                    score=np.array([hosted[features[i]['hosted_id']]['score_'+method] for i in index])
                    rank=ranks(score)
                    evaluate(mode,g,a,b,method,index,(rank<=49)[None,:],49,[roc_auc_score(y[index],score)])
                    for j,i in enumerate(index):
                        details.append([mode,g,a,b,method,"","",ids[i],score[j],rank[j],int(rank[j]<=49)])
                continue
            for method,X in [('bert',Z),('surface',counts)]:
                masks={quota:[] for quota in quotas}
                for seed in range(42,62):
                    rank=np.zeros(n,int)
                    seen=np.zeros(n,int)
                    for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(X)):
                        assert not set(tr)&set(te) and len(tr)==80 and len(te)==20
                        clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,solver="liblinear",random_state=42,max_iter=1000))
                        clf.fit(X[tr],y[tr])
                        score=clf.predict_proba(X[te])[:,1]
                        rank[te]=ranks(score)
                        seen[te]+=1
                        for j,i in enumerate(te):
                            details.append([mode,g,a,b,method,seed,fold,ids[i],score[j],rank[i],int(rank[i]<=10)])
                    assert np.all(seen==1)
                    for quota in quotas:
                        masks[quota].append(rank<=quota//5)
                for quota in quotas:
                    evaluate(mode,g,a,b,method,index,np.stack(masks[quota]),quota)
write("routing_replay.csv","mode card small large n method quota correct min_correct max_correct accuracy_pct J_per_request saved_pct min_save max_save gain_vs_random_pp gain_lo gain_hi transfer_auc small_only_retained large_only_lost",summary)
write("routing_decisions.csv","mode card small large method seed fold question score rank selected_small_half",details)
write("routing_repeats.csv","card small large method quota seed correct J_per_request saved_pct",per_repeat)
for r in summary:
    if r[6] in (49,50) or (r[3]=="9B" and (r[5]=="bert" or r[5] in ("large","small"))):
        print(*[round(x,3) if isinstance(x,float) else x for x in r])
