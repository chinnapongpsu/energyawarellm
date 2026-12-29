from __future__ import annotations
import re, shutil, subprocess
from pathlib import Path
def sandbox_available()->bool:
    """Require a locally available image; evaluation must never implicitly pull one."""
    if shutil.which("docker") is None: return False
    return subprocess.run(["docker","image","inspect","python:3.11-alpine"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
def _code_only(code: str) -> str:
    match=re.search(r"```(?:python)?\s*(.*?)```",code,re.S|re.I)
    return match.group(1).strip() if match else code
def evaluate(code:str, tests:list[str], setup:str="", timeout_s:int=5, work: Path | None=None)->dict:
    """Only executes in a locked-down Docker container; otherwise returns pending."""
    if not sandbox_available(): return {"status":"pending","reason":"docker unavailable; generated code was not executed"}
    work=(work or (Path("/tmp") / "mbpp-sandbox")).resolve(); work.mkdir(parents=True,exist_ok=True)
    source=work/"candidate.py"; source.write_text(_code_only(code)+"\n"+setup+"\n"+"\n".join(tests))
    cmd=["docker","run","--rm","--network","none","--read-only","--pids-limit","64","--memory","256m","--cpus","1","--cap-drop","ALL","--security-opt","no-new-privileges","--tmpfs","/tmp:rw,noexec,nosuid,size=16m","-v",f"{work}:/work:ro","-w","/work","python:3.11-alpine","python","candidate.py"]
    try:
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout_s)
        status="passed" if r.returncode==0 else ("syntax_error" if "SyntaxError" in r.stderr else "failed")
        return {"status":status,"returncode":r.returncode,"stdout":r.stdout,"stderr":r.stderr,"source_file":str(source)}
    except subprocess.TimeoutExpired:return {"status":"timeout"}
