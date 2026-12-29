from __future__ import annotations
import re,string
from collections import Counter
def normalize(text:str)->str:
    text=text.lower(); text="".join(c for c in text if c not in string.punctuation)
    return " ".join(w for w in text.split() if w not in {"a","an","the"})
def exact_match(prediction:str, answers:list[str])->float:
    p="" if prediction.strip()=="UNANSWERABLE" else prediction
    return float(any(normalize(p)==normalize(a) for a in answers))
def f1(prediction:str, answers:list[str])->float:
    p="" if prediction.strip()=="UNANSWERABLE" else prediction
    def one(a):
        pt=normalize(p).split(); at=normalize(a).split(); common=Counter(pt)&Counter(at); n=sum(common.values())
        if not pt or not at:return float(pt==at)
        return 2*n/(len(pt)+len(at))
    return max((one(a) for a in answers),default=one(""))
def score(prediction:str, answers:list[str],answerable:bool)->dict:
    return {"exact_match":exact_match(prediction,answers),"f1":f1(prediction,answers),"no_answer_correct":float((prediction.strip()=="UNANSWERABLE")== (not answerable))}
