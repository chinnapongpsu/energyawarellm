from __future__ import annotations
import argparse,json,signal,subprocess,sys,time,uuid
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
import yaml
from src.inference.ollama_client import OllamaClient
from src.measurement.ecofloc_adapter import EcoFloc
from src.measurement.energy_parser import parse_ecofloc_csv,validate_samples
from src.measurement.process_tracker import ollama_tree,runner_pids
from src.measurement.active_meter import ActiveMeter
from src.utils.io import append_jsonl,read_jsonl,write_json

def now(): return datetime.now(timezone.utc).isoformat()
def start_monitors(ecofloc,pid,components,directory,use_sudo=False):
    procs={}
    for component in components:
        try: procs[component]=subprocess.Popen(ecofloc.command(component,pid,-1,directory/component,use_sudo),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        except OSError: pass
    return procs
def stop_monitors(procs):
    result={}
    for name,p in procs.items():
        try: p.send_signal(signal.SIGINT); stdout,stderr=p.communicate(timeout=10)
        except Exception:
            p.kill(); stdout,stderr=p.communicate()
        result[name]={"returncode":p.returncode,"stdout":stdout,"stderr":stderr}
    return result
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='configs/experiment.yaml');p.add_argument('--manifest',default='data/manifests/queries.json');p.add_argument('--limit',type=int);p.add_argument('--datasets',nargs='*');p.add_argument('--run-id');p.add_argument('--repetitions',type=int);a=p.parse_args()
 cfg=yaml.safe_load(Path(a.config).read_text()); manifest=json.loads(Path(a.manifest).read_text()); run_id=a.run_id or datetime.now().strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
 if a.repetitions is not None: cfg['repetitions']=a.repetitions
 out=Path('results/raw')/f'{run_id}.jsonl'; existing={(r['query_id'],r['repetition']) for r in read_jsonl(out)}
 queries=[q for q in manifest['queries'] if not a.datasets or q['dataset'] in a.datasets]; queries=queries[:a.limit] if a.limit else queries
 client=OllamaClient(cfg['ollama_url'],cfg['model'],cfg['timeout_s']); client.health();client.ensure_model(); client.warmup({'temperature':cfg['temperature'],'num_ctx':cfg['num_ctx'],'num_predict':8,'seed':cfg['seed']})
 metadata={'run_id':run_id,'started':now(),'config':cfg,'manifest_checksum':manifest['checksum'],'model_show':client.show(),'process_tree_before':[x.to_dict() for x in ollama_tree()]};write_json(Path('results/raw')/f'{run_id}.metadata.json',metadata)
 eco=EcoFloc(interval_ms=cfg['measurement']['interval_ms'])
 for repetition in range(1,cfg['repetitions']+1):
  for order,q in enumerate(queries):
   if (q['query_id'],repetition) in existing: continue
   pids=runner_pids(); monitored=pids[:1]
   record={'experiment_id':cfg['experiment_id'],'run_id':run_id,'model':cfg['model'],'dataset':q['dataset'],'query_id':q['query_id'],'repetition':repetition,'query_order':order,'prompt_tokens':None,'output_tokens':None,'response':None,'latency_s':None,'ollama_total_duration_s':None,'ollama_load_duration_s':None,'ollama_prompt_eval_duration_s':None,'ollama_eval_duration_s':None,'cpu_process_energy_j':None,'gpu_process_energy_j':None,'ram_process_energy_j':None,'gpu_device_energy_j':None,'ollama_attributed_energy_j':None,'measurement_mode':cfg['measurement']['mode'],'measurement_status':'unavailable','monitored_pids':monitored,'measurement_start':None,'measurement_end':None,'request_start':None,'request_end':None,'quality_score':None,'error':None,'measurement_components':{}}
   directory=Path('results/energy')/run_id/q['query_id']/str(repetition); procs={}; active_meter=None
   try:
    if cfg['measurement'].get('active_hardware_window',False):
      active_meter=ActiveMeter(directory/'active_hardware',cfg['measurement'].get('gpu_interval_ms',100)); active_meter.start(); record['measurement_start']=now()
    if cfg['measurement']['mode']=='process' and monitored:
      procs=start_monitors(eco,monitored[0],cfg['measurement']['components'],directory,cfg['measurement'].get('use_sudo',False)); time.sleep(cfg['measurement'].get('monitor_startup_s',0.2));record['measurement_start']=now()
    record['request_start']=now(); r=client.chat(q['prompt'],{'temperature':cfg['temperature'],'num_ctx':cfg['num_ctx'],'num_predict':cfg['num_predict'],'seed':cfg['seed']},think=cfg['think'],keep_alive=cfg['keep_alive']);record['request_end']=now()
    record.update({'response':r.response,'latency_s':r.latency_s,'prompt_tokens':r.prompt_eval_count,'output_tokens':r.eval_count,'ollama_total_duration_s':r.total_duration_s,'ollama_load_duration_s':r.load_duration_s,'ollama_prompt_eval_duration_s':r.prompt_eval_duration_s,'ollama_eval_duration_s':r.eval_duration_s,'attempt':r.attempt})
   except Exception as e: record['error']=repr(e)
   finally:
    if active_meter:
      try:
       active=active_meter.stop(); record['active_hardware_measurement']=active.to_dict(); record['measurement_end']=now(); record['measurement_status']=active.status
       record['gpu_device_energy_j']=active.gpu_device_energy_j; record['cpu_package_energy_j']=active.cpu_package_energy_j; record['cpu_core_energy_j']=active.cpu_core_energy_j; record['ram_energy_j']=active.ram_energy_j
      except Exception as meter_error: record['active_hardware_measurement']={'status':'failed','error':repr(meter_error)}
    if procs:
      details=stop_monitors(procs);record['measurement_end']=now(); valid=[]
      for component,d in details.items():
       files=list((directory/component).glob('*.csv')); samples=[]
       try: samples=validate_samples(parse_ecofloc_csv(files[-1])) if files else []
       except ValueError as e: d['parse_error']=str(e)
       d['files']=[str(x) for x in files];d['samples']=len(samples);record['measurement_components'][component]=d
       if samples:
        energy=sum(x.energy_j for x in samples); key=f'{component}_process_energy_j';record[key]=energy;valid.append(component)
      record['measurement_status']='valid_estimated_process' if valid else 'failed_or_unsupported'
      # The estimates cover distinct hardware components and the same monitor window; only sum when every requested component produced data.
      if set(valid)==set(cfg['measurement']['components']):record['ollama_attributed_energy_j']=sum(record[f'{x}_process_energy_j'] for x in valid)
   append_jsonl(out,record)
 print(out)
if __name__=='__main__':main()
