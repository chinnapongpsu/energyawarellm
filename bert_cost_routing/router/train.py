#!/usr/bin/env python3
"""Step 2. Fine-tune a BERT classifier that predicts whether the small tier answers a prompt, pick the
operating threshold on a validation split, and evaluate routing on a held-out test split.

  python train.py --labels data/labels.jsonl --small 0.8B --large 9B --config config.json --out runs/0.8B_9B
The threshold is lowered over the validation scores for as long as the observed accuracy loss stays within --delta.
"""
import argparse, json, os, random
import numpy as np, torch
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
import theory

def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

def scores(model, tok, texts, dev, bs=32):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i+bs], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            out += torch.softmax(model(**b).logits, -1)[:, 1].cpu().tolist()
    return np.array(out)

def fit(xt, yt, xv, yv, encoder, epochs, lr, dev, bs=16):
    """Fine-tune the classifier and return the epoch with the best validation AUC."""
    yt = np.asarray(yt).astype(int); yv = np.asarray(yv).astype(int)
    tok = AutoTokenizer.from_pretrained(encoder); model = AutoModelForSequenceClassification.from_pretrained(encoder, num_labels=2).to(dev)
    pos = yt.mean(); w = torch.tensor([1 / (1 - pos + 1e-9), 1 / (pos + 1e-9)], dtype=torch.float32, device=dev); w = w / w.sum() * 2
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(xt) + bs - 1) // bs); sch = get_linear_schedule_with_warmup(opt, int(.1 * steps), steps); best = (-1, None)
    for ep in range(epochs):
        model.train(); order = np.random.permutation(len(xt))
        for i in range(0, len(order), bs):
            j = order[i:i+bs]; b = tok([xt[k] for k in j], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            loss = torch.nn.functional.cross_entropy(model(**b).logits, torch.tensor(yt[j], device=dev), weight=w)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
        auc = roc_auc_score(yv, scores(model, tok, xv, dev)) if 0 < yv.mean() < 1 else 0.0
        print(f"epoch {ep+1} val AUC {auc:.3f}", flush=True)
        if auc > best[0]: best = (auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1]); return model, tok, float(best[0])

def pick_threshold(sv, small_ok, large_ok, delta):
    """Lower the threshold over the validation scores while the observed accuracy loss stays within delta."""
    small_ok, large_ok = np.asarray(small_ok, bool), np.asarray(large_ok, bool); thr = 1.01
    for t in sorted(set(np.round(sv, 4)), reverse=True):
        if large_ok.mean() - np.where(sv >= t, small_ok, large_ok).mean() <= delta: thr = float(t)
        else: break
    return thr

def routing_metrics(y, large_ok, route_small, rho, kappa):
    """y: small tier correct; large_ok: large tier correct; route_small: router decision (all bool arrays)."""
    y, large_ok, r = map(lambda v: np.asarray(v, bool), (y, large_ok, route_small)); n = len(y); pi = y.mean()
    s = r[y].mean() if y.any() else 0.0; f = r[~y].mean() if (~y).any() else 0.0
    aLe = large_ok[y].mean() if y.any() else 1.0; aLh = large_ok[~y].mean() if (~y).any() else 0.0
    acc_router = np.where(r, y, large_ok).mean()
    return {"n": n, "pi_easy_share": pi, "true_easy_rate_s": s, "false_easy_rate_f": f, "routing_accuracy": (r == y).mean(),
            "precision_small": y[r].mean() if r.any() else float("nan"), "share_routed_small": r.mean(),
            "acc_always_small": y.mean(), "acc_always_large": large_ok.mean(), "acc_router": acc_router,
            "acc_loss_observed": large_ok.mean() - acc_router, "acc_loss_formula": theory.accuracy_loss(pi, s, f, aLe, aLh),
            "energy_saving_formula": theory.saving(pi, s, f, rho, kappa), "energy_saving_ideal": theory.saving(pi, 1, 0, rho, kappa),
            "energy_saving_cascade_perfect_check": theory.cascade_saving(pi, rho), "break_even_share": theory.break_even_share(rho, kappa),
            "small_correct_large_wrong_share": (y & ~large_ok).mean()}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--small", required=True); ap.add_argument("--large", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="bert-base-uncased"); ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--delta", type=float, default=0.02, help="tolerated accuracy loss")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--test-frac", type=float, default=0.25); ap.add_argument("--val-frac", type=float, default=0.15)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    cfg = json.load(open(a.config)); E = {t["name"]: t["energy_j"] for t in cfg["tiers"]}
    rho = E[a.small] / E[a.large]; kappa = cfg.get("router_energy_j", 0.0) / E[a.large]
    rows = [json.loads(l) for l in open(a.labels)]; random.shuffle(rows)
    nt = int(len(rows) * a.test_frac); nv = int(len(rows) * a.val_frac)
    test, val, train = rows[:nt], rows[nt:nt+nv], rows[nt+nv:]
    X = lambda R: [r["question"] for r in R]; Y = lambda R: np.array([r["correct"][a.small] for r in R], bool)
    LG = lambda R: np.array([r["correct"][a.large] for r in R], bool)
    dev = device(); model, tok, val_auc = fit(X(train), Y(train), X(val), Y(val), a.encoder, a.epochs, a.lr, dev)
    thr = pick_threshold(scores(model, tok, X(val), dev), Y(val), LG(val), a.delta)
    st = scores(model, tok, X(test), dev); yt_, lt = Y(test), LG(test)
    res = {"pair": [a.small, a.large], "encoder": a.encoder, "rho": rho, "kappa": kappa, "delta": a.delta, "threshold": thr,
           "sizes": {"train": len(train), "val": len(val), "test": len(test)}, "val_auc": val_auc,
           "test_auc": float(roc_auc_score(yt_, st)) if 0 < yt_.mean() < 1 else float("nan"),
           "test_at_threshold": {k: float(v) for k, v in routing_metrics(yt_, lt, st >= thr, rho, kappa).items()},
           "test_majority_baseline_routing_accuracy": float(max(yt_.mean(), 1 - yt_.mean()))}
    fpr, tpr, th = roc_curve(yt_, st); res["test_roc"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    res["test_sweep"] = [dict(threshold=float(t), **{k: float(v) for k, v in routing_metrics(yt_, lt, st >= t, rho, kappa).items()}) for t in np.linspace(0.05, 0.95, 19)]
    os.makedirs(a.out, exist_ok=True); model.save_pretrained(a.out); tok.save_pretrained(a.out)
    json.dump({"threshold": thr, "small": a.small, "large": a.large}, open(os.path.join(a.out, "router.json"), "w"))
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("test_roc", "test_sweep")}, indent=1))

if __name__ == "__main__": main()
