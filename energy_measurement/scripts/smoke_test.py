from __future__ import annotations
import subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
from src.inference.ollama_client import OllamaClient
from src.measurement.process_tracker import ollama_tree
def main():
 c=OllamaClient('http://127.0.0.1:11434','qwen3.5:0.8b-bf16');print(c.health());c.ensure_model();print(c.show());print(c.warmup({'temperature':0,'num_predict':8,'seed':42}));print([x.to_dict() for x in ollama_tree()])
if __name__=='__main__':main()
