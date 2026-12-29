from __future__ import annotations
import re
from typing import Any
from .common import query_id, sample, revision

def reference_number(answer: str) -> str | None:
    found=re.findall(r"####\s*([^\n]+)", answer)
    return found[-1].strip() if found else None
def prepare(dataset: Any, seed: int = 42) -> tuple[list[dict[str, Any]], str | None]:
    indexed=[dict(x, _index=i) for i,x in enumerate(dataset)]
    out=[]
    for x in sample(indexed,100,seed):
        prompt=(f"Solve this mathematical word problem. Give your final result on its own line as FINAL ANSWER: <number>.\n\n{x['question']}")
        oid=str(x["_index"])
        out.append({"dataset":"gsm8k","query_id":query_id("gsm8k",oid),"original_id":oid,"question":x["question"],
                    "prompt":prompt,"reference_answer":x["answer"],"reference_number":reference_number(x["answer"])})
    return out, revision(dataset)
