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
python pipeline/train_all.py --input path/to/posts.csv --brief path/to/brief.json
python pipeline/infer_all.py --input path/to/posts.csv --brief path/to/brief.json
python main.py
```

Then open <http://127.0.0.1:8000>. The first model run downloads Sentence Transformers / BERTopic
models and needs internet access. The chat model needs a local Ollama server (default
`http://127.0.0.1:11434`, model `qwen3:1.7b`).

No pipeline depends on the root `Data/` folder: pass the input CSV and brief JSON on the command
line. Every run's intermediate outputs stay under `--output-dir`, and planner-ready handoffs are
written once to `BudgetPlanner/data/` (not mirrored into per-run prediction folders). For a very
large CSV, `python pipeline/chunked_train.py --input big_posts.csv --brief brief.json` splits it into
temporary 5–10 GB chunks, deletes each chunk after sampling it, and trains once on the accumulated
creator sample. Remove generated intermediates with `python pipeline/cleanup.py`, adding `--yes` to
delete; trained models, reports and planner handoffs are kept.

## READMEs

- [Unified pipeline](pipeline/README.md)
- [Trend Scout](trend/README.md)
- [Influencer Intel](influencer_intel/README.md)
- [Campaign Auditor](CampaignAuditor/README.md)
- [Budget Planner](BudgetPlanner/README.md)
- [Assistant](assistant/README.md)

Each folder also has its own component requirements and evaluation notes where applicable; the root
`requirements.txt` covers the whole project.
