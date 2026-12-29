from pathlib import Path
import unittest
import tempfile
from src.datasets.common import query_id,sample
from src.evaluation.squad_eval import normalize,score as squad_score
from src.evaluation.gsm8k_eval import extract,equal
from src.inference.ollama_client import ns_to_seconds
from src.measurement.energy_parser import EnergySample,validate_samples,parse_ecofloc_csv
from src.analysis.summarize import summarize
from src.datasets import squad, gsm8k, mbpp
from src.measurement import process_tracker
from src.measurement.process_tracker import ProcessInfo
from src.utils.features import prompt_features

def test_sampling_and_ids_are_stable():
 assert sample([{'x':i} for i in range(10)],3,42)==sample([{'x':i} for i in range(10)],3,42)
 assert query_id('gsm8k','7')==query_id('gsm8k','7') and query_id('gsm8k','7')!=query_id('gsm8k','8')
def test_duration_conversion(): assert ns_to_seconds(1_500_000_000)==1.5 and ns_to_seconds(None) is None
def test_squad_unanswerable_and_normalization():
 assert normalize('The, Cat!')=='cat'; assert squad_score('UNANSWERABLE',[],False)['no_answer_correct']==1
 assert squad_score('Paris',['Paris','City of Paris'],True)['exact_match']==1
def test_gsm8k_extraction():
 assert extract('work\nFINAL ANSWER: 1,200.0')=='1200.0'; assert equal('1200.0','1,200')
def test_energy_csv_and_invalid_values():
 with tempfile.TemporaryDirectory() as directory:
  f=Path(directory)/'x.csv';f.write_text('2025-01-01 00:00:00,12,3.0,0.3\n')
  assert parse_ecofloc_csv(f)[0].energy_j==.3
  try:validate_samples([EnergySample('x',1,1,-1)])
  except ValueError:pass
  else:raise AssertionError('negative energy must fail')
def test_summary_excludes_missing_energy():
 r=summarize([{'dataset':'a','error':None,'latency_s':1,'prompt_tokens':2,'output_tokens':3,'cpu_process_energy_j':None,'gpu_process_energy_j':2,'ram_process_energy_j':None,'ollama_attributed_energy_j':None}])[0]
 assert r['gpu_process_energy']['n']==1 and r['cpu_process_energy']['n']==0 and r['valid_energy_measurements']==0
def test_preparers_produce_expected_counts():
 s=[{'id':str(i),'context':'c','question':'q','answers':{'text':['a'] if i<50 else []}} for i in range(100)]
 g=[{'question':'q','answer':'work #### 2'} for _ in range(100)]
 m=[{'task_id':i,'text':'do x','test_list':['assert True']} for i in range(100)]
 assert len(squad.prepare(s)[0])==100 and len(gsm8k.prepare(g)[0])==100 and len(mbpp.prepare(m)[0])==100
def test_ollama_runner_markers_cover_llama_server():
 p=ProcessInfo(1,0,'llama-server','/usr/local/lib/ollama/llama-server --model x')
 original=process_tracker.ollama_tree
 try:
  process_tracker.ollama_tree=lambda:[p]
  assert process_tracker.runner_pids()==[1]
 finally: process_tracker.ollama_tree=original
def test_dataset_revision_is_serializable():
 class Version:
  def __str__(self): return '1.2.3'
 class Info: version=Version()
 class Dataset: info=Info()
 from src.datasets.common import revision
 assert revision(Dataset())=='1.2.3'
def test_router_features_are_deterministic():
 f=prompt_features('Write Python code for 2 + 2.', 'mbpp')
 assert f['task_family']=='code_generation' and f['numeric_literal_count']==2 and f['contains_code_cue']

def load_tests(loader, tests, pattern):
 """Expose the lightweight assertion-style checks to the stdlib test runner."""
 cases=[]
 for name, value in sorted(globals().items()):
  if name.startswith('test_') and callable(value):
   cases.append(unittest.FunctionTestCase(value))
 return unittest.TestSuite(cases)
