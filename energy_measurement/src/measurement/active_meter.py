"""Short-window hardware power measurements around one inference request.

These counters are deliberately kept separate from EcoFloc PID attribution:
RAPL is package/core (system CPU scope) and nvidia-smi is whole-device GPU
scope.  Neither is mislabeled as process energy.
"""
from __future__ import annotations
import csv, os, re, signal, subprocess, time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

@dataclass
class ActiveMeasurement:
    window_s: float
    cpu_package_energy_j: float | None = None
    cpu_core_energy_j: float | None = None
    cpu_package_avg_power_w: float | None = None
    cpu_core_avg_power_w: float | None = None
    ram_energy_j: float | None = None
    gpu_device_energy_j: float | None = None
    gpu_avg_power_w: float | None = None
    gpu_peak_power_w: float | None = None
    cpu_scope: str = "system package/core RAPL"
    ram_scope: str = "unsupported: no DRAM RAPL event exposed"
    gpu_scope: str = "whole NVIDIA device from nvidia-smi"
    status: str = "pending"
    def to_dict(self): return asdict(self)

class ActiveMeter:
    def __init__(self, output_dir: Path, gpu_interval_ms: int = 100):
        self.output_dir=Path(output_dir); self.output_dir.mkdir(parents=True,exist_ok=True)
        self.gpu_interval_ms=gpu_interval_ms; self.started=None; self.perf=None; self.gpu=None
    def start(self):
        self.started=time.monotonic()
        perf_out=self.output_dir/'perf_stat.txt'; gpu_out=self.output_dir/'nvidia_smi.csv'
        self.perf=subprocess.Popen(
            ['perf','stat','-a','-e','power/energy-pkg/,power/energy-cores/','--no-big-num','-x,','-o',str(perf_out),'--','sleep','3600'],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        self.gpu=subprocess.Popen(
            ['nvidia-smi','--query-gpu=timestamp,power.draw','--format=csv,noheader,nounits',f'-lms',str(self.gpu_interval_ms)],
            stdout=gpu_out.open('w'),stderr=subprocess.DEVNULL,start_new_session=True,text=True)
    def _stop(self, proc):
        if proc is None: return
        try: os.killpg(proc.pid,signal.SIGINT)
        except ProcessLookupError: return
        try: proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait(timeout=3)
    def stop(self) -> ActiveMeasurement:
        ended=time.monotonic(); self._stop(self.gpu); self._stop(self.perf)
        m=ActiveMeasurement(window_s=max(ended-(self.started or ended),0.0))
        perf_file=self.output_dir/'perf_stat.txt'
        if perf_file.exists():
            vals={}
            for line in perf_file.read_text(errors='replace').splitlines():
                bits=line.split(',')
                if len(bits)>=2:
                    try: vals[bits[2].strip()]=float(bits[0].strip())
                    except (ValueError,IndexError): pass
            m.cpu_package_energy_j=vals.get('power/energy-pkg/')
            m.cpu_core_energy_j=vals.get('power/energy-cores/')
            if m.window_s > 0:
                m.cpu_package_avg_power_w = m.cpu_package_energy_j / m.window_s if m.cpu_package_energy_j is not None else None
                m.cpu_core_avg_power_w = m.cpu_core_energy_j / m.window_s if m.cpu_core_energy_j is not None else None
        powers=[]; gpu_file=self.output_dir/'nvidia_smi.csv'
        if gpu_file.exists():
            with gpu_file.open(newline='') as stream:
                for row in csv.reader(stream):
                    if len(row)>=2:
                        try: powers.append(float(row[1].strip()))
                        except ValueError: pass
        if powers:
            m.gpu_avg_power_w=sum(powers)/len(powers); m.gpu_peak_power_w=max(powers)
            m.gpu_device_energy_j=m.gpu_avg_power_w*m.window_s
        if m.cpu_package_energy_j is not None or m.gpu_device_energy_j is not None: m.status='valid_system_window'
        else: m.status='unsupported'
        return m
