"""Deterministic, model-independent query features for profile-based routing."""
from __future__ import annotations
import re
from typing import Any

def prompt_features(prompt: str, dataset: str) -> dict[str, Any]:
    words=re.findall(r"\b\w+\b", prompt)
    numbers=re.findall(r"(?<!\w)[+-]?(?:\d[\d,]*(?:\.\d+)?)(?!\w)", prompt)
    lines=prompt.count("\n")+1
    return {
        "dataset":dataset,
        "prompt_char_count":len(prompt),
        "prompt_word_count":len(words),
        "prompt_line_count":lines,
        "numeric_literal_count":len(numbers),
        "numeric_character_ratio":sum(c.isdigit() for c in prompt)/max(1,len(prompt)),
        "contains_code_cue":dataset=="mbpp" or any(x in prompt.lower() for x in ("python", "function", "code")),
        "contains_context":dataset=="squad_v2",
        "task_family":{"squad_v2":"extractive_qa","mbpp":"code_generation","gsm8k":"math_reasoning"}.get(dataset,"other"),
    }
