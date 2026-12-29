from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
from datasets import load_dataset
from src.datasets import squad,mbpp,gsm8k
from src.utils.io import write_json,sha256
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',default='data/manifests/queries.json');p.add_argument('--seed',type=int,default=42);a=p.parse_args()
 datasets=[('squad_v2',lambda:load_dataset('rajpurkar/squad_v2',split='validation'),squad.prepare),('mbpp',lambda:load_dataset('google-research-datasets/mbpp',split='test'),mbpp.prepare),('gsm8k',lambda:load_dataset('openai/gsm8k','main',split='test'),gsm8k.prepare)]
 rows=[]; revisions={}
 for name,load,fn in datasets:
  prepared,rev=fn(load(),a.seed); rows+=prepared; revisions[name]=rev
 if len(rows)!=300 or len({x['query_id'] for x in rows})!=300: raise RuntimeError('manifest must contain 300 unique records')
 manifest={'seed':a.seed,'dataset_revisions':revisions,'queries':rows};manifest['checksum']=sha256({'seed':a.seed,'dataset_revisions':revisions,'queries':rows});write_json(Path(a.output),manifest);print(a.output,manifest['checksum'])
if __name__=='__main__':main()
