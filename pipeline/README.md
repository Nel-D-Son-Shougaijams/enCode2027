# Unified Pipeline

Entry points for running the whole project on a dataset supplied as an argument. These scripts do
not read the root `Data/` folder. Every command requires both an input CSV and a campaign brief
JSON; a missing file stops before any pipeline runs.

Run the commands from the project root. Install dependencies once with:

```text
python -m pip install -r requirements.txt
```

## Commands

Clean only:

```text
python pipeline/clean_data.py --input path/to/posts.csv --brief path/to/brief.json
```

Clean and train all trainable models in sequence (Trend Scout BERTopic + forecaster, Influencer
Intel, Campaign Auditor anomaly model):

```text
python pipeline/train_all.py --input path/to/posts.csv --brief path/to/brief.json
```

Clean and run inference for all pipelines using the already-trained models:

```text
python pipeline/infer_all.py --input path/to/posts.csv --brief path/to/brief.json
```

Every command accepts `--output-dir` (default `pipeline_data/`). Use a dedicated folder per run if
you want to keep previous outputs. Planner predictions/handoffs are written once, under
`BudgetPlanner/data/`; run intermediates are not mirrored there or into a `predictions/` folder.

`pipeline/infer_all.py` needs the Trend Scout models (`trend/models/bertopic_model` and
`trend/models/forecaster.joblib`) and the Influencer Intel model
(`influencer_intel/models/influencer_intel.joblib`). It does **not** refit the Trend Scout BERTopic
model; it labels new posts with the saved one. Campaign Auditor content classification runs during
cleaning; if `CampaignAuditor/anomaly_detection/models/auditor.joblib` is missing, anomaly checks are
skipped and the auditor output records `anomaly_assessment = Not checked`.

## Input schema

The CSV is passed by path to every pipeline, so it must satisfy their needed columns:

- `post_id, user_id, date, caption, views` — `caption` and `views` are required for the full
  pipeline; `post_id`/`user_id` are needed for creator-level outputs and joins.
- Optional: `username` (or `creator_name`), `followers, likes, comments, shares, platform`.
- `followers` is needed by Budget Planner to price creators. If it is missing or has no valid
  values, the assistant reports that follower counts are missing rather than guessing prices.
- Without a `caption` column, Influencer Intel can still run alone, but Trend Scout and Campaign
  Auditor cannot, and content classification has nothing to score.

The campaign brief JSON is used by Campaign Auditor content classification and Budget Planner. It
can include `campaign_description`, `desired_topics`, `avoid_topics`, `target_audience` and an
optional `budget` / `constraints` block.

## Output layout

`clean_data.py` reads the supplied CSV in place and writes:

- `pipeline_data/brief.json` — a small copy of the supplied brief.
- `pipeline_data/trend/clean.csv` and `rejected.csv` — Trend Scout cleaning.
- `pipeline_data/influencer_intel/clean.csv` and `DATA_REPORT.md`.
- `pipeline_data/campaign_auditor/` — Campaign Auditor `clean.csv`, `all_creators.csv`,
  `suspicious.csv`, `not_flagged.csv`, `DATA_REPORT.md`.

`train_all.py` runs `clean_data.py`, then:

- reads `pipeline_data/trend/clean.csv` directly and writes `posts_with_topics.csv` and
  `weekly_topics.csv` beside it, without copying them into `trend/data/`; models and reports go to
  `trend/models/` and `trend/report/`;
- trains Influencer Intel into `influencer_intel/models/` and `influencer_intel/report/`;
- trains Campaign Auditor anomaly detection into `CampaignAuditor/anomaly_detection/models/` and
  `CampaignAuditor/report/`.

`infer_all.py` runs `clean_data.py`, then updates the single set of persistent planner handoffs under
`BudgetPlanner/data/`:

- `trends.csv`, `trend_predictions.csv`, `post_topics.csv` (if available)
- `intel.csv`
- `auditor/all_creators.csv`, `auditor/suspicious.csv`, `auditor/not_flagged.csv`,
  `auditor/DATA_REPORT.md`

Its `--output-dir` still contains the per-pipeline cleaned data for that run; there is no
`predictions/` mirror. `post_topics.csv` is removed when a new inference run has no `user_id`, so an
old dataset's topics are not silently reused.

## Very large CSV files

`train_all.py` reads its whole input into memory and writes several cleaned copies, so it is not
meant for a 70 GB file directly. For a very large CSV, use the chunked wrapper:

```text
python pipeline/chunked_train.py --input big_posts.csv --brief path/to/brief.json
```

It streams the input into temporary **5–10 GB** chunks (`--chunk-gb`, default 8), keeps all rows for
a deterministic sample of creators from every chunk (preserving complete creator histories and the
full date range), deletes each chunk immediately, then trains once with `train_all.py` on the
accumulated sample (`--sample-gb`, default 0.5) and deletes the sample and run intermediates.
The input must have a `user_id` column. Because the models are batch-trained, training once on the
combined sample avoids the later chunks overwriting models trained on earlier chunks. Use
`--work-dir` to put temporary chunks on another drive and `--keep-work` to keep the sample for
debugging. The script requires at least about the chunk size plus sample size in free disk space.

## Storage and cleanup

A run stores cleaned copies for the three pipelines because each needs a different column set. Keep
`--output-dir` only if you need that run's debug tables; otherwise delete it after checking the
planner handoffs.

To list and remove generated intermediate data (cleaned post files, embedding caches and failed
assistant work folders) without deleting trained models, reports, planner plans or the planner
handoffs:

```text
python pipeline/cleanup.py          # preview
python pipeline/cleanup.py --yes    # delete intermediates
```

Add `--private` to also delete the assistant's uploaded/anonymised posts and name mapping under
`assistant/private/`.
