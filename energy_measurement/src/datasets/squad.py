from __future__ import annotations
from typing import Any
from .common import query_id, sample, revision

def prepare(dataset: Any, seed: int = 42) -> tuple[list[dict[str, Any]], str | None]:
    rows = [dict(x) for x in dataset]
    answerable = [x for x in rows if x["answers"]["text"]]
    impossible = [x for x in rows if not x["answers"]["text"]]
    chosen = sample(answerable, 50, seed) + sample(impossible, 50, seed + 1)
    output=[]
    for x in chosen:
        prompt=("Answer using only the provided context. If the answer is absent, reply exactly UNANSWERABLE.\n\n"
                f"Context:\n{x['context']}\n\nQuestion: {x['question']}\nAnswer:")
        output.append({"dataset":"squad_v2","query_id":query_id("squad_v2",x["id"]),"original_id":x["id"],
            "context":x["context"],"question":x["question"],"prompt":prompt,"references":x["answers"]["text"],
            "answerable":bool(x["answers"]["text"])})
    return output, revision(dataset)
