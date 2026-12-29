from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import shutil, subprocess, time
from .energy_parser import parse_ecofloc_csv, validate_samples

@dataclass
class Capability:
    component:str; supported:bool; scope:str; method:str; reason:str|None=None
    def to_dict(self): return asdict(self)

class EcoFloc:
    """Adapter for EcoFloc's documented PID mode. Values remain estimates per its docs."""
    def __init__(self, executable: str="ecofloc", interval_ms:int=100): self.executable=executable; self.interval_ms=interval_ms
    def capabilities(self) -> list[Capability]:
        found=bool(shutil.which(self.executable))
        return [Capability("cpu",found,"process","EcoFloc load-based PID estimate",None if found else "ecofloc not found"),
          Capability("ram",found,"process","EcoFloc load-based PID estimate",None if found else "ecofloc not found"),
          Capability("gpu",found,"process","EcoFloc GPU estimate using nvidia-smi", "requires a functioning nvidia-smi" if found else "ecofloc not found")]
    def command(self, component:str,pid:int,timeout_s:int,output_dir:Path, use_sudo: bool=False) -> list[str]:
        if component not in {"cpu","ram","gpu"}: raise ValueError(component)
        output_dir.mkdir(parents=True,exist_ok=True)
        command=[self.executable,f"--{component}","-p",str(pid),"-i",str(self.interval_ms),"-t",str(timeout_s),"-d","-f",str(output_dir)+"/"]
        return ["sudo","-n",*command] if use_sudo else command
    def collect(self, component:str,pid:int,timeout_s:int,output_dir:Path, use_sudo: bool=False) -> dict:
        command=self.command(component,pid,timeout_s,output_dir,use_sudo); started=time.time()
        proc=subprocess.run(command,capture_output=True,text=True,timeout=timeout_s+10)
        files=list(output_dir.glob("*.csv")); samples=validate_samples(parse_ecofloc_csv(files[-1])) if files else []
        return {"command":command,"returncode":proc.returncode,"stdout":proc.stdout,"stderr":proc.stderr,"files":[str(x) for x in files],"samples":len(samples),"started":started,"ended":time.time()}
