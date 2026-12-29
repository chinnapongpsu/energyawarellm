#!/usr/bin/env python3
"""Mixed benchmark for routing among several models: GSM8K, MMLU, MMLU-Pro and MATH level 5 (integer answers only).

  python mixed.py build --out data/mixed.jsonl                       # fixed sample, seed 42
  python mixed.py label --config config.json --tier NAME --questions data/mixed.jsonl --out data/mixed_NAME.jsonl --workers 4
One tier per output file, resumable. The API key is read from the variable named in api_key_env.
"""
import argparse, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from llm_client import load_config, chat, GSM8K_PROMPT, gsm8k_gold, gsm8k_correct
MCQ = "Answer the following multiple-choice question. Think briefly, then give the letter on the last line in the form '#### <letter>'.\n\nQuestion: {q}"

def build(out, per_source, n_probe, seed=42):
    """Equal numbers from four sources. The probe file holds separate hard questions, used only to choose models and sources."""
    from datasets import load_dataset
    rnd = random.Random(seed); pool = {}
    mc = lambda q, ch: q + "\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCDEFGHIJ", ch))
    pool["gsm8k"] = [{"id": f"gsm8k-{i}", "question": e["question"], "gold": gsm8k_gold(e["answer"])} for i, e in enumerate(load_dataset("openai/gsm8k", "main", split="test"))]
    pool["mmlu"] = [{"id": f"mmlu-{i}", "question": mc(e["question"], e["choices"]), "gold": "ABCD"[e["answer"]]} for i, e in enumerate(load_dataset("cais/mmlu", "all", split="test"))]
    pool["mmlu_pro"] = [{"id": f"mmlupro-{e['question_id']}", "question": mc(e["question"], e["options"]), "gold": e["answer"]} for e in load_dataset("TIGER-Lab/MMLU-Pro", split="test")]
    pool["math5"] = []
    for sub in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
        for i, e in enumerate(load_dataset("EleutherAI/hendrycks_math", sub, split="test")):
            g = re.findall(r"\\boxed\{(-?\d+)\}", e["solution"])
            if e["level"] == "Level 5" and g: pool["math5"].append({"id": f"math5-{sub}-{i}", "question": e["problem"], "gold": float(g[-1])})
    main_, probe = [], []
    for s, rows in pool.items():
        k = n_probe if s in ("mmlu_pro", "math5") else 0
        pick = [dict(r, source=s) for r in rnd.sample(rows, min(len(rows), per_source + k))]; probe += pick[:k]; main_ += pick[k:]
    rnd.shuffle(main_)
    for path, rows in ((out, main_), (out.replace(".jsonl", "_probe.jsonl"), probe)):
        with open(path, "w") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(path, len(rows), {s: sum(r["source"] == s for r in rows) for s in pool})

def prompt(r): return (MCQ if r["source"].startswith("mmlu") else GSM8K_PROMPT).format(q=r["question"])
def correct(r, text):
    if not r["source"].startswith("mmlu"):
        b = re.findall(r"\\boxed\{([^{}]*)\}", text)
        return gsm8k_correct(text, r["gold"]) or ("####" not in text and bool(b) and gsm8k_correct("#### " + b[-1], r["gold"]))
    m = re.findall(r"####\s*\**\(?([A-J])\b", text) or re.findall(r"(?i:answer)\s*(?:is|:)?\s*\**\(?([A-J])\b", text)
    return bool(m) and m[-1] == r["gold"]

def label(a):
    cfg = load_config(a.config); tier = next(t for t in cfg["tiers"] if t["name"] == a.tier)
    Q = [json.loads(l) for l in open(a.questions)]; Q = Q[:a.n] if a.n else Q
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set(); todo = [r for r in Q if r["id"] not in done]
    def one(r):
        try: text, u, s = chat(tier, prompt(r), cfg["generation"])
        except Exception as e: print("skip", r["id"], type(e).__name__, getattr(e, "code", ""), file=sys.stderr); return None
        return {"id": r["id"], "source": r["source"], "tier": a.tier, "model": tier["model"], "correct": correct(r, text), "tokens": u.get("completion_tokens"),
                "prompt_tokens": u.get("prompt_tokens"), "seconds": round(s, 2), "cost": u.get("cost"), "answer": text}
    with open(a.out, "a") as f, ThreadPoolExecutor(a.workers) as ex:
        for rec in ex.map(one, todo):
            if rec: f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "label"]); ap.add_argument("--out", required=True); ap.add_argument("--config"); ap.add_argument("--tier")
    ap.add_argument("--questions"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-source", type=int, default=750); ap.add_argument("--n-probe", type=int, default=50); a = ap.parse_args()
    build(a.out, a.per_source, a.n_probe) if a.cmd == "build" else label(a)
