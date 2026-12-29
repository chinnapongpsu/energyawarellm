from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path

@dataclass(frozen=True)
class ProcessInfo:
    pid:int; ppid:int; comm:str; args:str
    def to_dict(self): return asdict(self)

def processes() -> list[ProcessInfo]:
    result=[]
    for p in Path("/proc").iterdir():
        if not p.name.isdigit(): continue
        try:
            stat=(p/"stat").read_text(); fields=stat.rsplit(") ",1)[1].split()
            args=(p/"cmdline").read_bytes().replace(b"\0",b" ").decode(errors="replace").strip()
            result.append(ProcessInfo(int(p.name),int(fields[1]),(p/"comm").read_text().strip(),args))
        except (OSError,IndexError): pass
    return result

def ollama_tree() -> list[ProcessInfo]:
    allp=processes(); bypid={p.pid:p for p in allp}
    roots=[p for p in allp if "ollama" in p.comm.lower() or "ollama" in p.args.lower()]
    ids={p.pid for p in roots}; changed=True
    while changed:
        changed=False
        for p in allp:
            if p.ppid in ids and p.pid not in ids: ids.add(p.pid); changed=True
    return [bypid[x] for x in sorted(ids)]

def runner_pids() -> list[int]:
    """Return the model-execution process, across Ollama runner implementations.

    Current Ollama releases commonly execute llama.cpp as ``llama-server``;
    older releases expose an ``ollama runner`` process.
    """
    markers = ("runner", "llama-server", "llama_server")
    return [p.pid for p in ollama_tree()
            if any(marker in p.args.lower() or marker in p.comm.lower() for marker in markers)]
