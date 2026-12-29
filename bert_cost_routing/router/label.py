#!/usr/bin/env python3
"""Step 1. Ask every tier every question and record which tiers answer correctly.

  python label.py --config config.json --split test --n 500 --out data/labels_test.jsonl
Resumable: questions already in the output file are skipped. One line per question:
  {"id", "question", "gold", "correct": {tier: bool}, "tokens": {tier: n}, "seconds": {tier: s}, "answers": {tier: text}}
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from llm_client import load_config, chat, GSM8K_PROMPT, gsm8k_gold, gsm8k_correct

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=0, help="number of questions (0 = all)"); ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=1, help="parallel questions (keep 1 for local servers)")
    a = ap.parse_args()
    from datasets import load_dataset
    cfg = load_config(a.config); ds = load_dataset("openai/gsm8k", "main", split=a.split)
    idx = range(a.offset, len(ds) if not a.n else min(len(ds), a.offset + a.n))
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    def one(i):
        ex = ds[i]; gold = gsm8k_gold(ex["answer"]); rec = {"id": f"{a.split}-{i}", "question": ex["question"], "gold": gold,
                                                           "correct": {}, "tokens": {}, "seconds": {}, "answers": {}}
        for t in cfg["tiers"]:
            text, usage, sec = chat(t, GSM8K_PROMPT.format(q=ex["question"]), cfg["generation"])
            rec["correct"][t["name"]] = gsm8k_correct(text, gold); rec["tokens"][t["name"]] = usage.get("completion_tokens")
            rec["seconds"][t["name"]] = round(sec, 3); rec["answers"][t["name"]] = text
        return rec
    todo = [i for i in idx if f"{a.split}-{i}" not in done]
    with open(a.out, "a") as f, ThreadPoolExecutor(a.workers) as ex:
        for k, rec in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            if k % 20 == 0: print(f"{k}/{len(todo)}", file=sys.stderr)
    print("wrote", a.out)

if __name__ == "__main__": main()
