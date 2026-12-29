from __future__ import annotations
import re
from decimal import Decimal, InvalidOperation
def extract(text:str)->str|None:
    matches=re.findall(r"FINAL\s+ANSWER\s*:\s*([+-]?[\d,]+(?:\.\d+)?)",text,re.I)
    return matches[-1].replace(",","") if matches else None
def equal(a:str|None,b:str|None)->bool:
    if a is None or b is None:return False
    try:return Decimal(a.replace(",",""))==Decimal(b.replace(",",""))
    except InvalidOperation:return False
def score(response:str,reference:str|None)->dict:
    value=extract(response); return {"extracted_answer":value,"extraction_success":value is not None,"numeric_correct":equal(value,reference)}
