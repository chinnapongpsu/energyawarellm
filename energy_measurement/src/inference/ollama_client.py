from __future__ import annotations
from dataclasses import dataclass
import time
from typing import Any
import requests

def ns_to_seconds(value: int | float | None) -> float | None:
    return None if value is None else float(value) / 1_000_000_000

@dataclass
class ChatResult:
    response: str; latency_s: float; attempt: int; raw: dict[str, Any]
    total_duration_s: float|None; load_duration_s: float|None
    prompt_eval_duration_s: float|None; eval_duration_s: float|None
    prompt_eval_count: int|None; eval_count: int|None

class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout_s: float=180, session: Any=None):
        self.base_url=base_url.rstrip("/"); self.model=model; self.timeout_s=timeout_s; self.session=session or requests.Session()
    def health(self) -> dict[str, Any]:
        r=self.session.get(self.base_url+"/api/version",timeout=self.timeout_s); r.raise_for_status(); return r.json()
    def show(self) -> dict[str, Any]:
        r=self.session.post(self.base_url+"/api/show",json={"name":self.model},timeout=self.timeout_s); r.raise_for_status(); return r.json()
    def ensure_model(self) -> None:
        r=self.session.get(self.base_url+"/api/tags",timeout=self.timeout_s); r.raise_for_status()
        if self.model not in {m.get("name") for m in r.json().get("models",[]) }: raise RuntimeError(f"model unavailable: {self.model}")
    def chat(self, prompt: str, options: dict[str, Any], think: bool=False, keep_alive: int|str=-1, retries: int=2) -> ChatResult:
        payload={"model":self.model,"messages":[{"role":"user","content":prompt}],"stream":False,"options":options,"keep_alive":keep_alive,"think":think}
        last=None
        for attempt in range(1,retries+2):
            begin=time.time()
            try:
                r=self.session.post(self.base_url+"/api/chat",json=payload,timeout=self.timeout_s); r.raise_for_status(); data=r.json()
                return ChatResult(data.get("message",{}).get("content",""),time.time()-begin,attempt,data,
                    *[ns_to_seconds(data.get(k)) for k in ("total_duration","load_duration","prompt_eval_duration","eval_duration")],
                    data.get("prompt_eval_count"),data.get("eval_count"))
            except requests.RequestException as exc: last=exc
        raise RuntimeError(f"Ollama request failed after {retries+1} attempts: {last}")
    def warmup(self, options: dict[str, Any]) -> ChatResult: return self.chat("Reply with OK.",options,think=False)
