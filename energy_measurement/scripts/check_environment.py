from __future__ import annotations
import json,platform,shutil,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
from src.inference.ollama_client import OllamaClient
from src.measurement.ecofloc_adapter import EcoFloc
from src.measurement.process_tracker import ollama_tree
from src.utils.io import write_json
def run(cmd):
 try:return subprocess.run(cmd,capture_output=True,text=True,timeout=20).stdout.strip()
 except Exception as e:return f'ERROR: {e}'
def main():
 r={'platform':platform.platform(),'python':sys.version,'lscpu':run(['lscpu']),'memory':run(['free','-h']),'nvidia_smi':run(['nvidia-smi']),'ollama_version':run(['ollama','--version']),'ecofloc_path':shutil.which('ecofloc'),'ecofloc_capabilities':[x.to_dict() for x in EcoFloc().capabilities()],'ollama_process_tree':[x.to_dict() for x in ollama_tree()]}
 try:r['ollama_api']=OllamaClient('http://127.0.0.1:11434','qwen3.5:0.8b-bf16').health()
 except Exception as e:r['ollama_api_error']=str(e)
 write_json(Path('results/summaries/environment.json'),r);print(json.dumps(r,indent=2))
if __name__=='__main__':main()
