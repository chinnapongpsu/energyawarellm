from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
from src.evaluation import squad_eval,gsm8k_eval,mbpp_eval
from src.utils.io import read_jsonl,append_jsonl,write_json
def main():
 p=argparse.ArgumentParser();p.add_argument('results');p.add_argument('--manifest',default='data/manifests/queries.json');p.add_argument('--output');a=p.parse_args(); queries={x['query_id']:x for x in json.loads(Path(a.manifest).read_text())['queries']}
 out=Path(a.output) if a.output else Path('results/evaluations')/(Path(a.results).stem+'.jsonl'); code_root=out.parent/(out.stem+'_mbpp_code')
 existing=read_jsonl(out)
 done={(r['query_id'],r['repetition'],r.get('scenario')) for r in existing}
 if len(done)!=len(existing): raise RuntimeError(f'duplicate evaluated records in {out}')
 aggregates={}
 for r in read_jsonl(Path(a.results)):
  key=(r['query_id'],r['repetition'],r.get('scenario'))
  if key in done: continue
  q=queries[r['query_id']]; response=r.get('response','')
  if q['dataset']=='squad_v2': score=squad_eval.score(response,q['references'],q['answerable'])
  elif q['dataset']=='gsm8k':score=gsm8k_eval.score(response,q['reference_number'])
  else: score=mbpp_eval.evaluate(response,q['test_list'],q.get('test_setup_code',''),work=code_root/f"{r['query_id']}_rep{r['repetition']}")
  append_jsonl(out,{**r,'quality':score})
  done.add(key)
 rows=read_jsonl(out)
 for dataset in ('squad_v2','gsm8k','mbpp'):
  q=[x['quality'] for x in rows if x['dataset']==dataset]
  if dataset=='squad_v2': aggregates[dataset]={'n':len(q),'exact_match_mean':sum(x['exact_match'] for x in q)/len(q) if q else None,'f1_mean':sum(x['f1'] for x in q)/len(q) if q else None,'no_answer_accuracy':sum(x['no_answer_correct'] for x in q)/len(q) if q else None}
  elif dataset=='gsm8k': aggregates[dataset]={'n':len(q),'numeric_accuracy':sum(x['numeric_correct'] for x in q)/len(q) if q else None,'extraction_success_rate':sum(x['extraction_success'] for x in q)/len(q) if q else None}
  else: aggregates[dataset]={'n':len(q),'pass_at_1':sum(x['status']=='passed' for x in q)/len(q) if q else None,'statuses':{s:sum(x['status']==s for x in q) for s in sorted({x['status'] for x in q})}}
 write_json(out.with_suffix('.summary.json'),aggregates); print(out)
if __name__=='__main__':main()
