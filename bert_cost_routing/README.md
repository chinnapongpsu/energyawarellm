# Cost comparison and BERT routing

Compares two hosted models, `qwen4-35b-a3b` and `qwen4-max`, on 2,919 questions from GSM8K, MMLU, MMLU-Pro and MATH (level 5, integer answers). A BERT classifier then reads each question and decides which model should answer it.

## Rebuild the tables from the recorded data

```sh
cd bert_cost_routing
python cost.py      # charges, answers gained and lost, cost per additional correct answer
python tables.py    # LaTeX tables and the share of each benchmark sent to the smaller model
```

| File | Content |
|---|---|
| `data/hosted.csv` | Score, charge and output tokens of both models for each question. Charges are in the units returned by the endpoint |
| `data/routing_scores.jsonl` | Scores of BERT and three baselines for each question, from a classifier that did not see it |
| `data/routing_eval.json` | Results of the cross-validated evaluation, with a separate threshold for each fold. The thresholds are not stored, so `evaluate.py` is needed to repeat the decisions |

In `hosted.csv`, `pilot` marks questions whose text also appeared in the pilot that selected the models, and `duplicate` marks a repeated question.

## Run the experiment again

Any endpoint compatible with the OpenAI chat API works if it returns `usage.cost`. The API key is read from an environment variable and is never stored in a file.

```sh
cd bert_cost_routing
pip install -r requirements.txt
cd router
cp config.example.json config.json          # set base_url, name and model for each model; max_tokens is 4096
export LLM_API_KEY=...
mkdir -p data runs
python mixed.py build --out data/mixed.jsonl
python mixed.py label --config config.json --tier SMALL --questions data/mixed.jsonl --out data/mixed_small.jsonl
python mixed.py label --config config.json --tier LARGE --questions data/mixed.jsonl --out data/mixed_large.jsonl
python evaluate.py --questions data/mixed.jsonl --small data/mixed_small.jsonl --large data/mixed_large.jsonl --out runs/eval.json
```

`SMALL` and `LARGE` stand for the `name` of each model in `config.json`. `evaluate.py` uses five folds, a target accuracy loss of 2 points and seed 42. `label.py`, `train.py` and `route.py` train and use a single router on GSM8K. `mock_endpoint.py` is a fake server for testing those three scripts. It does not return a cost.

## Local replay

`local_replay/replay.py` trains a classifier on BERT features of the 100 GSM8K questions in `../energy_measurement` and applies its decisions to the recorded energies. `local_replay/encode.py` computes the features. It needs a local copy of `bert-base-uncased` and a CSV file with the columns `question`, `hosted_id` and `text`.

## Reading the results

BERT recognizes mainly the type of task. Within a single benchmark its scores separate easy and difficult questions poorly, and simple text counts give similar savings. Savings do not include the cost of running the classifier.
