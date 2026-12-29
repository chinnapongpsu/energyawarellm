#!/usr/bin/env python3
"""SMOKE TEST ONLY. A fake OpenAI-compatible server whose 'models' answer GSM8K questions correctly with a
probability that falls with the number of solution steps. It exists to test the pipeline without a real LLM.
Nothing it produces is an experimental result.   python mock_endpoint.py 8099
"""
import json, sys, hashlib, re
from http.server import BaseHTTPRequestHandler, HTTPServer
from datasets import load_dataset
SKILL = {"mock-small": 2.6, "mock-medium": 4.2, "mock-large": 6.5, "mock-xlarge": 9.0}
DB = {}
for split in ("train", "test"):
    for ex in load_dataset("openai/gsm8k", "main", split=split):
        DB[ex["question"].strip()] = (ex["answer"].split("####")[-1].strip(), ex["answer"].count("<<"))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); prompt = body["messages"][-1]["content"]
        q = prompt.split("Problem:")[-1].strip(); gold, steps = DB.get(q, ("0", 3))
        u = int(hashlib.sha256((body["model"] + q).encode()).hexdigest()[:8], 16) / 0xffffffff
        ok = u < 1 / (1 + 2.718 ** (steps - SKILL.get(body["model"], 3)))
        text = f"reasoning...\n#### {gold if ok else '-1'}"
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}], "usage": {"completion_tokens": 40 * steps}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out)
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
