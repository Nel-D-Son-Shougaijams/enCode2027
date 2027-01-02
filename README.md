# Spend It Right

End-to-end creator campaign planning from post data:

- **Trend Scout** (`trend/`) — topic clustering and 4-week topic-growth forecasting.
- **Influencer Intel** (`influencer_intel/`) — next-post performance prediction with a range.
- **Campaign Auditor** (`CampaignAuditor/`) — caption content fit, avoided-topic risk and anomaly
  checks.
- **Budget Planner** (`BudgetPlanner/`) — constrained mixed-integer selection of creators and posts.
- **Unified pipeline** (`pipeline/`) — clean/train/infer orchestration for all of the above.
- **Assistant** (`assistant/`) — local chat UI that ties upload, agents and planner together.

## Quick start

```text
python -m pip install -r requirements.txt
python main.py
```

Then open <http://127.0.0.1:8000>. The first model run downloads Sentence Transformers / BERTopic
models and needs internet access. The chat model needs a local Ollama server (default
`http://127.0.0.1:11434`, model `qwen3:1.7b`).

No pipeline depends on the root `Data/` folder: pass the input CSV and brief JSON on the command
line. Every run's intermediate outputs stay under `--output-dir`, and planner-ready handoffs are
written once to `BudgetPlanner/data/` (not mirrored into per-run prediction folders). For a very
large CSV, use the root chunked helpers:

```text
python train_large.py big_posts.csv                  # train sequentially, memory-aware
python train_all.py big_posts.csv --jobs 2           # train pipelines in parallel with logs
```

`train_large.py` streams the input in bounded chunks, keeps samples of creator histories and
captioned posts, anonymises IDs/handles, and writes work data under `outputs/training/`.
`train_all.py` builds the same samples once and runs Trend Scout, Influencer Intel and anomaly
training concurrently, writing logs to `outputs/logs/` and reports to `outputs/evaluation/`. Both
scale limits to available RAM. Remove generated intermediates with `python pipeline/cleanup.py`,
adding `--yes` to delete; trained models, reports and planner handoffs are kept.
`holdout_test.py` recreates the training, It takes in a dataset and splits it into two sections by 80-20. The 80% section is used for training and 20% is used to compare the model's predition. To recreate the original reports, First recreate the dataset as told in the `DATABASE_README.md` file and then pass it to the script, it will recreate the reports. 
`data_stats` gives information about the database like: date range, no. of creators, etc.
Root helpers: `main.py` starts the assistant server, `data_stats.py` summarises per-creator post
counts and date ranges without loading a whole CSV, `train_all.py`/`train_large.py` train from large
files, and `pipeline/` contains the argument-driven clean/train/infer entry points.

## READMEs

- [Unified pipeline](pipeline/README.md)
- [Trend Scout](trend/README.md)
- [Influencer Intel](influencer_intel/README.md)
- [Campaign Auditor](CampaignAuditor/README.md) —
  [anomaly detection](CampaignAuditor/anomaly_detection/README.md) and
  [content classification](CampaignAuditor/content_classification/README.md)
- [Budget Planner](BudgetPlanner/README.md)
- [Assistant](assistant/README.md)

Each folder also has its own component requirements and evaluation notes where applicable; the root
`requirements.txt` covers the whole project.
