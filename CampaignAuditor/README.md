# Campaign Auditor

Flags creator histories that need a human look and scores how well each creator's captions fit a
campaign brief. It does not decide that anyone committed fraud.

**Status:** tested with synthetic creators and a stand-in caption encoder. The Sentence Transformers
model path and real data have not been validated; treat scores as review aids, not proof.

Run the combined pipeline from this folder (`CampaignAuditor/`):

```text
python -m pip install -r requirements.txt   # or install the root requirements.txt
python run_pipeline.py --input posts.csv --brief content_classification/data/example_brief.json
python anomaly_detection/train.py --data ../BudgetPlanner/data/auditor/clean.csv
python run_pipeline.py --input posts.csv --brief content_classification/data/example_brief.json
```

The first combined run cleans the data, scores content fit, and (with no anomaly model yet) marks
everyone's anomaly assessment as `Not checked`. After training the anomaly model, the same command
marks creators `suspicious` or `not flagged`. Every creator is content-scored once.

`run_pipeline.py` default output folder is `BudgetPlanner/data/auditor/`. Use `--outdir PATH` to
change it, `--map source=target` / `--dayfirst` for unusual input columns/dates, `--config
settings.json` for content-classification settings, and `--hide-names` only for outputs you intend
to share.

Combined outputs in the output folder:

- `clean.csv` — cleaned, caption-normalised posts.
- `all_creators.csv` — one row per creator with `content_fit_score`,
  `avoid_topic_risk_score`, `anomaly_assessment`, `anomaly_evidence`, `status`, etc.
- `suspicious.csv` — creators with status `suspicious`.
- `not_flagged.csv` — everyone else.
- `DATA_REPORT.md` — data-quality report.

The planner needs `anomaly_assessment` and `content_fit_score`; `all_creators.csv` always includes
both. In combined files the anomaly caption score is called `caption_shift_score` (higher = more
unusual), while content classification's `content_consistency_score` is higher = steadier.

## Inputs

Combined pipeline requires `post_id, user_id, date, views, caption`. Optional columns include
`likes, comments, shares`. Captions can be blank for a few rows, but a missing `caption` column
stops content classification. Other columns (including `username`/`creator_name`, `followers`,
`platform`) are ignored and removed from cleaned data before training or inference. The anomaly
model can be trained on any number of creators; small datasets use simple reference pools and skip
detectors that cannot be assessed.

The first Sentence Transformers run downloads its caption model, so it needs internet access and the
Python ML dependencies.

## Standalone components

Both halves can also be run independently from this folder. Each has its own README with a module
map, full flags and limitations:

- [Anomaly detection](anomaly_detection/README.md)
- [Content classification](content_classification/README.md)

### Anomaly detection

```text
python anomaly_detection/prepare.py --input posts.csv
python anomaly_detection/train.py
python anomaly_detection/infer.py --hide-names
python anomaly_detection/evaluate.py
```

- Required columns: `post_id, user_id, date, views`; optional `caption`, `likes, comments,
  shares`. Any other columns (including `username`/`creator_name`) are dropped before training or
  inference.
- Defaults: clean file `anomaly_detection/data/clean.csv`, cache
  `anomaly_detection/data/embedding_cache.npz`, model `anomaly_detection/models/auditor.joblib`,
  reports in `report/` (`DATA_REPORT.md`, `MODEL_REPORT.md`, `EVALUATION_REPORT.md`), inference output
  `data/audit.csv`.
- `train.py --embedder hashing` uses the weaker word-overlap fallback; combined `run_pipeline.py`
  needs the `st` Sentence Transformers backend for the anomaly check, so a model trained with
  `hashing` is skipped and reported as `Not checked`. Retrain with the default before relying on
  anomaly results.
- Output scores are 0-1 percentiles (higher = more unusual), including
  `history_integrity_score` and `content_consistency_score`. Blank means not assessed.
  `Needs review` = one check or the Isolation Forest flagged; `Highly suspicious` = two or more.
- From Python: `from infer import audit; table = audit(clean_dataframe)` with `anomaly_detection/` on
  `sys.path`.

### Content classification

```text
python content_classification/prepare.py --input posts.csv
python content_classification/infer.py --brief content_classification/data/example_brief.json --data content_classification/data/clean.csv
python content_classification/evaluate.py
```

- `prepare.py` requires `post_id, user_id, date, caption` and writes
  `content_classification/data/clean.csv` plus `.report.json`; extra columns (including
  `username`/`creator_name`) are dropped.
- `infer.py` writes `data/content_classification/content_fit.csv` and `.json` by default; the
  embedding cache lives in `content_classification/embeddings/`.
- `content_fit_score` (0-100) is a weighted mix of recency-weighted relevant-post share and
  similarity strength. `avoid_topic_risk_score` (0-100) measures avoided-topic matches after stance
  checks; a single match still appears in evidence. `content_consistency_score` here is higher =
  steadier (different from the anomaly column of the same name).
- Settings override example: `--config settings.json` with `{"relevant_threshold": 0.4,
  "half_life_days": 60}`. `target_audience` is kept in the brief but not scored.
- Evaluation labels need `post_id, relevant, avoid` columns; use
  `evaluate.py --make-template 150 --labels my_labels.csv`, fill them in, then run with
  `--labels my_labels.csv --brief your_brief.json`. The report goes to `report/CONTENT_EVALUATION_REPORT.md`.

## Limits

- A real viral run can look like inflation; a real break can look like deletion.
- Deleting the start or end of a history leaves no gap and will usually be missed.
- Captions that are short, emoji-only or mixed-language make checks weaker.
- The default content model is mainly English; captions only, no images or video.
- Similarity finds the subject, not the stance; stance checking is a second pass and can be disabled
  by unavailable models, in which case matches stay flagged.
- A creator altered consistently across the whole history cannot be detected from that history.
