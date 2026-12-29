from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

@dataclass
class EnergySample:
    timestamp:str; pid:int; power_w:float; energy_j:float

def parse_ecofloc_csv(path: Path) -> list[EnergySample]:
    samples=[]
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if len(row)<4: continue
            try: samples.append(EnergySample(row[0].strip(),int(row[1]),float(row[2]),float(row[3])))
            except ValueError: continue
    return samples

def validate_samples(samples: Iterable[EnergySample]) -> list[EnergySample]:
    good=list(samples)
    if any(x.energy_j < 0 or x.power_w < 0 for x in good): raise ValueError("negative EcoFloc energy or power")
    return good
