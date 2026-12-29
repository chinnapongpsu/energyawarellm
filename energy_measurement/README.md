# Energy measurement

Sends one request at a time to a local Ollama server and records the energy used during each request.

- **CPU package:** the RAPL counter `power/energy-pkg/`, read with `perf stat`.
- **GPU board:** power from `nvidia-smi` every 100 ms. Mean power times the length of the window gives energy.

Both values cover the whole component, including other activity during the window. Idle power is not subtracted. The meter is `src/measurement/active_meter.py`.

## Requirements

Linux with an Intel CPU that exposes RAPL, an NVIDIA GPU, `perf`, `nvidia-smi`, Ollama, and Python 3.10 or later. Reading RAPL system-wide usually needs `kernel.perf_event_paranoid` set to 0 or lower, or root access. The scoring of MBPP runs generated code in a Docker container without network access and needs the image `python:3.11-alpine`.

## Run an experiment

```sh
cd energy_measurement
pip install -r requirements.txt
ollama pull qwen3.5:2b-bf16
python scripts/check_environment.py
python scripts/prepare_datasets.py                       # 100 questions each from GSM8K, MBPP and SQuAD v2, seed 42
python scripts/run_experiment.py --config configs/rtx3050_2b.yaml --run-id my_run
python scripts/evaluate_results.py results/raw/my_run.jsonl
python -m unittest tests.test_core
```

`run_experiment.py` resumes a run when it is given the same `--run-id`. Model names and generation settings are in `configs/`. Use `ollama ps` after loading a model to see how it is divided between the CPU and the GPU.

`ecofloc_adapter.py` is an optional interface to EcoFloc, which estimates the energy of a process. The configurations here do not use it.

## Recorded data

| File | Content |
|---|---|
| `data/per_request.csv` | 6,300 requests: 7 configurations, 3 workloads, 100 questions, 3 repetitions. Energy is in joules. `correct` is given for GSM8K |
| `data/measurements.csv` | Mean power at the socket for each configuration. One value covers the three workloads of a run |
| `data/items.csv` | Identifiers of the GSM8K and MBPP questions in the original datasets |
| `data/placement.csv` | Model sizes and GPU memory reported by Ollama on the RTX 5060 Ti |

The MBPP prompt does not state the function name that the tests expect. Use these records for energy, not for the quality of code. For one MBPP request (4B, RTX 5060 Ti), `latency_s` is the length of the measurement window, because the client clock gave an inconsistent value.

## Analysis

`analysis/analyze.py` writes the summaries and figures to `results/`. `analysis/electricity.py` adds the electricity expense at an illustrative rate of 4 THB/kWh. `analysis/tables.py` writes the LaTeX tables. Intervals come from 10,000 paired resamples of the questions.
