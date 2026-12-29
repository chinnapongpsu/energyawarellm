from __future__ import annotations
import random
from typing import Any
from src.utils.io import sha256

SEED = 42
def sample(rows: list[dict[str, Any]], count: int, seed: int = SEED) -> list[dict[str, Any]]:
    if len(rows) < count: raise ValueError(f"need {count} records, found {len(rows)}")
    return random.Random(seed).sample(rows, count)
def query_id(dataset: str, original_id: str) -> str:
    return f"{dataset}_{sha256(str(original_id))[:16]}"
def revision(dataset: Any) -> str | None:
    info = getattr(dataset, "info", None)
    value = getattr(info, "version", None)
    return str(value) if value is not None else None
