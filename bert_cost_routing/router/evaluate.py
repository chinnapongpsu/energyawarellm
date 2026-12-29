#!/usr/bin/env python3
"""Cross-validated routing accuracy and API cost on questions labelled with two real models.

  python evaluate.py --questions data/mixed.jsonl --small data/mixed_small.jsonl --large data/mixed_max.jsonl --out runs/eval_mixed.json
Protocol, fixed before the labels were complete: 5 folds stratified by source and label, seed 42, default training
settings of train.py (4 epochs, 3e-5, bert-base-uncased, 256 tokens), 15 % of each training part for epoch and
threshold selection, delta 0.02 as the main operating point and 0.01 and 0.05 as secondary ones. Every question is
scored once, by a model that did not see it. Baselines on the same folds: source of the question only, surface
counts, TF-IDF, always small, always large, and a random router with the same share. Costs are the amounts that the
API returned for each request. 95 % intervals come from 2,000 bootstrap resamples of the questions and do not include
training variation. The classifier's own cost is not included.
"""
import argparse, json, random, re
import numpy as np, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from train import fit, scores, pick_threshold, device

def surface(t): return np.array([[len(q.split()), len(re.findall(r"\d+", q)), q.count(".") + q.count("?")] for q in t], float)
def read(f): return {r["id"]: r for r in map(json.loads, open(f))}

def point(y, lg, cs, cl, r):
    acc = np.where(r, y, lg).mean(); share = r.mean()
    return {"routing_accuracy": (r == y).mean(), "share_small": share, "true_easy_rate": r[y].mean(), "false_easy_rate": r[~y].mean(), "answer_accuracy": acc,
            "accuracy_loss": lg.mean() - acc, "random_same_share_loss": share * (lg.mean() - y.mean()), "cost_saving": 1 - np.where(r, cs, cl).sum() / cl.sum()}

def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x, required=True) for x in ("--questions", "--small", "--large", "--out")]
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--deltas", type=float, nargs="+", default=[0.02, 0.01, 0.05])
    ap.add_argument("--encoder", default="bert-base-uncased"); ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = device()
    S, L = read(a.small), read(a.large); Q = sorted((q for q in map(json.loads, open(a.questions)) if q["id"] in S and q["id"] in L), key=lambda q: q["id"]); n = len(Q)
    x = np.array([q["question"] for q in Q], object); src = np.array([q["source"] for q in Q]); ids = [q["id"] for q in Q]
    y = np.array([S[i]["correct"] for i in ids], bool); lg = np.array([L[i]["correct"] for i in ids], bool); cs = np.array([S[i]["cost"] for i in ids], float); cl = np.array([L[i]["cost"] for i in ids], float)
    K = ("bert", "source", "surface", "tfidf"); P = {k: np.zeros(n) for k in K}; R = {(k, d): np.zeros(n, bool) for k in K for d in a.deltas}; strat = np.char.add(src, y.astype(int).astype(str))
    for f, (tr, te) in enumerate(StratifiedKFold(a.folds, shuffle=True, random_state=a.seed).split(x, strat)):
        tr, va = train_test_split(tr, test_size=.15, random_state=a.seed, stratify=strat[tr]); print("fold", f + 1, len(tr), len(va), len(te), flush=True)
        m, tok, _ = fit(list(x[tr]), y[tr], list(x[va]), y[va], a.encoder, a.epochs, 3e-5, dev)
        o = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression()).fit(src[tr].reshape(-1, 1), y[tr])
        s = make_pipeline(StandardScaler(), LogisticRegression()).fit(surface(x[tr]), y[tr])
        t = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(max_iter=1000)).fit(x[tr], y[tr])
        g = {"bert": lambda j: scores(m, tok, list(x[j]), dev), "source": lambda j: o.predict_proba(src[j].reshape(-1, 1))[:, 1],
             "surface": lambda j: s.predict_proba(surface(x[j]))[:, 1], "tfidf": lambda j: t.predict_proba(x[j])[:, 1]}
        for k in K:
            v = g[k](va); P[k][te] = g[k](te)
            for d in a.deltas: R[k, d][te] = P[k][te] >= pick_threshold(v, y[va], lg[va], d)
        del m
    rng = np.random.default_rng(a.seed); B = [rng.integers(0, n, n) for _ in range(2000)]; ci = lambda v: [float(q) for q in np.nanpercentile(v, [2.5, 97.5])]
    auc = lambda k, b: roc_auc_score(y[b], P[k][b]) if 0 < y[b].mean() < 1 else np.nan
    res = {"n": n, "missing": sum(1 for _ in open(a.questions)) - n, "acc_small": y.mean(), "acc_large": lg.mean(), "only_small": int((y & ~lg).sum()), "only_large": int((~y & lg).sum()), "neither": int((~y & ~lg).sum()),
           "cost_small": cs.mean(), "cost_large": cl.mean(), "always_small": point(y, lg, cs, cl, np.ones(n, bool)), "ideal": point(y, lg, cs, cl, y), "majority_routing_accuracy": max(y.mean(), 1 - y.mean()),
           "by_source": {s: {"n": int((src == s).sum()), "acc_small": y[src == s].mean(), "acc_large": lg[src == s].mean(), "bert_auc": float(auc("bert", np.where(src == s)[0]))} for s in sorted(set(src))}}
    for k in K:
        res[k] = {"auc": float(auc(k, np.arange(n))), "auc_ci": ci([auc(k, b) for b in B]), "accuracy_at_0.5": ((P[k] >= .5) == y).mean()}
        for d in a.deltas:
            q = point(y, lg, cs, cl, R[k, d]); bs = [point(y[b], lg[b], cs[b], cl[b], R[k, d][b]) for b in B] if d == a.deltas[0] else []
            for z in ("routing_accuracy", "accuracy_loss", "cost_saving"):
                if bs: q[z + "_ci"] = ci([w[z] for w in bs])
            if bs: q["gain_over_random_ci"] = ci([w["random_same_share_loss"] - w["accuracy_loss"] for w in bs])
            res[k][f"delta_{d}"] = q
    json.dump(res, open(a.out, "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
    with open(a.out.replace(".json", "_scores.jsonl"), "w") as h:
        for i in range(n): h.write(json.dumps({"id": ids[i], "benchmark": src[i], "cost_small": cs[i], "cost_large": cl[i], "small": bool(y[i]), "large": bool(lg[i]), **{"score_" + k: round(float(P[k][i]), 4) for k in K}}) + "\n")

if __name__ == "__main__": main()
