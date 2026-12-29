#!/usr/bin/env python3
"""Step 3. The router at run time: classify the prompt, pick a tier, forward the prompt, return the answer.

  python route.py --router runs/0.8B_9B --config config.json "A shop sells 3 pens for 2 dollars ..."
  echo "prompt" | python route.py --router runs/0.8B_9B --config config.json --dry-run
"""
import argparse, json, os, sys, time, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from llm_client import load_config, chat

class Router:
    def __init__(self, path, cfg):
        meta = json.load(open(os.path.join(path, "router.json"))); self.thr = meta["threshold"]
        tiers = {t["name"]: t for t in cfg["tiers"]}; self.small, self.large = tiers[meta["small"]], tiers[meta["large"]]
        self.tok = AutoTokenizer.from_pretrained(path); self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        self.gen = cfg["generation"]
    def decide(self, prompt):
        with torch.no_grad():
            p = torch.softmax(self.model(**self.tok(prompt, truncation=True, max_length=256, return_tensors="pt")).logits, -1)[0, 1].item()
        return (self.small if p >= self.thr else self.large), p
    def answer(self, prompt):
        tier, p = self.decide(prompt); text, usage, sec = chat(tier, prompt, self.gen)
        return {"tier": tier["name"], "p_easy": p, "answer": text, "seconds": sec, "expected_energy_j": tier["energy_j"]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--router", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="only show the routing decision"); ap.add_argument("prompt", nargs="?")
    a = ap.parse_args(); r = Router(a.router, load_config(a.config)); prompt = a.prompt or sys.stdin.read()
    if a.dry_run:
        t0 = time.perf_counter(); tier, p = r.decide(prompt)
        print(json.dumps({"tier": tier["name"], "p_easy": round(p, 4), "threshold": r.thr, "decision_ms": round(1e3 * (time.perf_counter() - t0), 1)}))
    else: print(json.dumps(r.answer(prompt), ensure_ascii=False, indent=1))
