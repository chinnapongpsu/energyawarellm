"""Minimal client for OpenAI-compatible chat endpoints. Standard library only."""
import json, os, re, time, urllib.request, urllib.error

def load_config(path):
    cfg = json.load(open(path))
    assert cfg["tiers"], "config needs at least one tier"
    return cfg

def chat(tier, prompt, gen, timeout=600, retries=3):
    """Send one prompt to one tier. Returns (text, usage dict, seconds)."""
    body = {"model": tier["model"], "messages": [{"role": "user", "content": prompt}], "stream": False,
            "temperature": gen.get("temperature", 0), "max_tokens": gen.get("max_tokens", 512)}
    if "seed" in gen: body["seed"] = gen["seed"]
    body.update(gen.get("extra_body", {})); body.update(tier.get("extra_body", {}))   # e.g. {"think": false} for Ollama
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(tier.get("api_key_env", ""), "")
    if key: headers["Authorization"] = "Bearer " + key
    url = tier["base_url"].rstrip("/") + "/chat/completions"
    for attempt in range(retries):
        try:
            t0 = time.monotonic()
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
            return out["choices"][0]["message"]["content"] or "", out.get("usage", {}), time.monotonic() - t0
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            if attempt == retries - 1: raise
            time.sleep(2 ** attempt)

GSM8K_PROMPT = ("Solve the following problem. Show your reasoning briefly, then give the final numeric answer "
                "on the last line in the form '#### <number>'.\n\nProblem: {q}")

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")
def gsm8k_gold(answer_field):
    return float(answer_field.split("####")[-1].strip().replace(",", ""))
def gsm8k_extract(text):
    """Number after the last '####', otherwise the last number in the text. None if there is none."""
    tail = text.split("####")[-1] if "####" in text else text
    m = _NUM.findall(tail) or _NUM.findall(text)
    if not m: return None
    try: return float(m[-1 if "####" not in text else 0].replace(",", "").rstrip("."))
    except ValueError: return None
def gsm8k_correct(text, gold):
    p = gsm8k_extract(text)
    return p is not None and abs(p - gold) < 1e-4
