from __future__ import annotations
from typing import Any
from .common import query_id, sample, revision

def prepare(dataset: Any, seed: int=42) -> tuple[list[dict[str, Any]], str | None]:
    rows=[dict(x) for x in dataset]
    out=[]
    for x in sample(rows,100,seed):
        task_id=str(x.get("task_id",x.get("id")))
        text=x.get("text",x.get("prompt",""))
        prompt=("Write executable Python code defining the function required by this task. Return only Python code.\n\nTask:\n"+text)
        out.append({"dataset":"mbpp","query_id":query_id("mbpp",task_id),"original_id":task_id,"description":text,
                    "prompt":prompt,"test_list":x.get("test_list",[]),"test_setup_code":x.get("test_setup_code","")})
    return out, revision(dataset)
