from __future__ import annotations
import statistics
from collections import defaultdict
from typing import Any
def _stats(values:list[float])->dict[str,Any]:
    if not values:return {"n":0,"mean":None,"median":None,"p95":None,"std":None}
    vals=sorted(values); return {"n":len(vals),"mean":statistics.mean(vals),"median":statistics.median(vals),"p95":vals[min(len(vals)-1, int(.95*(len(vals)-1)))],"std":statistics.stdev(vals) if len(vals)>1 else 0.0}
def summarize(records:list[dict[str,Any]])->list[dict[str,Any]]:
    groups=defaultdict(list)
    for r in records:groups[r["dataset"]].append(r)
    out=[]
    for dataset,rows in groups.items():
        entry={"dataset":dataset,"queries":len(rows),"successful_inference":sum(not bool(x.get("error")) for x in rows)}
        for source,label in [("latency_s","latency"),("prompt_tokens","prompt_tokens"),("output_tokens","output_tokens"),("cpu_process_energy_j","cpu_process_energy"),("gpu_process_energy_j","gpu_process_energy"),("ram_process_energy_j","ram_process_energy"),("ollama_attributed_energy_j","ollama_attributed_energy")]:
            entry[label]=_stats([float(x[source]) for x in rows if x.get(source) is not None])
        entry["valid_energy_measurements"]=entry["ollama_attributed_energy"]["n"]
        # Active-window hardware measurements use explicit system/device scope
        # and must not be folded into the EcoFloc process-energy fields above.
        active_fields={
            "cpu_package_avg_power_w": "cpu_package_power",
            "cpu_core_avg_power_w": "cpu_core_power",
            "gpu_avg_power_w": "gpu_device_power",
            "gpu_peak_power_w": "gpu_device_peak_power",
            "cpu_package_energy_j": "cpu_package_energy",
            "cpu_core_energy_j": "cpu_core_energy",
            "gpu_device_energy_j": "gpu_device_energy",
            "ram_energy_j": "ram_energy",
        }
        for source,label in active_fields.items():
            entry[label]=_stats([float(x.get("active_hardware_measurement",{}).get(source)) for x in rows if x.get("active_hardware_measurement",{}).get(source) is not None])
        entry["valid_active_hardware_measurements"]=sum(x.get("active_hardware_measurement",{}).get("status")=="valid_system_window" for x in rows)
        out.append(entry)
    return out
