"""Estimate the electricity expense of each model choice. Run analyze.py first."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root/'results'
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def write(name, rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

# Average socket power times the duration of one 100-question workload.
rate=4.0   # Illustrative THB/kWh. Costs scale linearly with this rate.
kwh={(r['card'],r['model']):float(r['wall_est_j'])*100/3.6e6
      for r in read(out/'conditions.csv') if r['task']=='GSM8K'}
local=[]
for r in read(out/'choices.csv'):
    g,s,l=r['card'],r['smaller'],r['larger']
    a,b=kwh[g,s],kwh[g,l]
    net=int(r['net'])
    local.append(dict(card=g,small=s,large=l,net=net,small_kWh=a,large_kWh=b,
                      extra_kWh=b-a,kWh_per_net=(b-a)/net,THB_per_kWh=rate,
                      small_THB=a*rate,large_THB=b*rate,extra_THB=(b-a)*rate,
                      THB_per_net=(b-a)*rate/net))
write('electricity',local)
