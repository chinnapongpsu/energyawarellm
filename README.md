# Energy and cost of language model selection

**Authors:** Chinnapong Angsuchotmetee & Chinnapong Rakmai

Code and data for two linked experiments on the cost of choosing a larger language model.

| Folder | Content |
|---|---|
| [`energy_measurement/`](energy_measurement) | Measures CPU and GPU energy for each request to a local model served by Ollama, and compares model sizes on two consumer graphics cards |
| [`bert_cost_routing/`](bert_cost_routing) | Compares the charges of two hosted models on four benchmarks and tests a BERT classifier that selects the model for each question |

Each folder has its own README and `requirements.txt`. The recorded data are included, so the tables can be rebuilt without running a model.

```sh
python3 energy_measurement/analysis/analyze.py      # needs NumPy and Matplotlib
python3 energy_measurement/analysis/electricity.py
python3 energy_measurement/analysis/tables.py
python3 bert_cost_routing/cost.py                   # needs NumPy
python3 bert_cost_routing/tables.py
```

## License

The code is released under the MIT License. The benchmark questions are not redistributed. The scripts download them from their original sources, which have their own licenses.
