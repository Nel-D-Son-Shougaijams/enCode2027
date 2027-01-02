# Campaign Auditor — Anomaly Detection

Scores each creator's post history for unusual patterns that deserve a human review. It does not
prove fraud or fake engagement; outputs are review aids. The combined Campaign Auditor flow in
[`../README.md`](../README.md) calls this component, and it can also be run on its own.

**Status:** tested on synthetic creators with the hashing fallback encoder
(`CampaignAuditor/tests/test_auditor.py`). Real data and the default Sentence Transformers path have
not been validated.

## Run

Run these commands from `CampaignAuditor/`:

```text
python anomaly_detection/prepare.py --input posts.csv
python anomaly_detection/train.py
python anomaly_detection/infer.py --data anomaly_detection/data/clean.csv
python anomaly_detection/evaluate.py
```

Train once, then rerun `infer.py` whenever new data arrives. For the combined output used by the
planner, see `../README.md` (`run_pipeline.py`). Training and inference default to the paths below;
every script accepts flags to override them.

```text
prepare.py  --input posts.csv --output data/clean.csv --report report/DATA_REPORT.md
            [--map source=target ...] [--dayfirst]
train.py    --data anomaly_detection/data/clean.csv --model anomaly_detection/models/auditor.joblib
            --report report/MODEL_REPORT.md [--embedder auto|st|hashing]
infer.py    --data anomaly_detection/data/clean.csv --model anomaly_detection/models/auditor.joblib
            --output data/audit.csv [--as-of DATE] [--hide-names]
evaluate.py --data anomaly_detection/data/clean.csv --model anomaly_detection/models/auditor.joblib
            --report report/EVALUATION_REPORT.md [--draws 20] [--seed 2027]
```

## Input and cleaning

Required columns after optional `--map` renaming: `post_id, user_id, date, views`.
Optional columns: `caption, likes, comments, shares`. Every other column (including
`username`/`creator_name`, `followers`, `platform`) is discarded before the file is loaded, and
outputs contain only the canonical fields plus scores.

`prepare.py` keeps posts with missing or invalid engagement counts (recorded in the data report) so
that missing metrics do not create false history gaps. It drops rows with missing IDs/dates,
duplicate `post_id` (last row kept), and future dates. Dates accept ISO, mixed date strings (use
`--dayfirst` for DD/MM/YYYY) and Unix seconds/milliseconds. It writes a sorted clean CSV and
`report/DATA_REPORT.md`.

## How it works

`features.py` builds three detectors per creator, using the full supplied history:

1. **Spikes/drops** (`spike_check`): a 14-day window of at least two posts where every post is far
   above or below the creator's other posts. The weakest post in the window is used, so one viral
   post does not trigger it.
2. **History gaps** (`history_check`): the longest gap compared with that creator's own other gaps.
3. **Content consistency** (`content_check`): similarity of the last 5 captions to earlier captions,
   compared with earlier 5-post blocks. Cached Sentence Transformers vectors are reused when
   available.

`features.creator_features` builds posting-cadence and engagement features for an Isolation Forest.
`scoring.py` converts raw detector outputs and Isolation Forest scores into percentiles against
reference creators (`0` to `1`, higher = more unusual):

- `performance_anomaly_score` — spike/drop detector
- `history_integrity_score` — gap detector
- `content_consistency_score` — caption-shift detector (higher = more unusual here)
- `anomaly_score` — Isolation Forest score
- `overall_assessment` — `Normal`, `Needs review` (one check or the forest flagged),
  `Highly suspicious` (two or more checks flagged), or `Not enough data`

`train.py` splits creators deterministically into train/development/test (hash order with
small-data fallbacks), fits candidate Isolation Forests on training creators, chooses settings by
development AUC on altered development draws, and stores reference percentiles plus the data hash.
`infer.py` scores every creator in a cleaned CSV; `--hide-names` replaces IDs with sequential
aliases in the output only. `evaluate.py` runs repeated sampled-alteration draws and writes a
comparison against simpler detection methods.

## Modules

| File | Responsibility |
|---|---|
| `config.py` | Package paths, detector thresholds, split ratios and the embedding model name. |
| `prepare.py` | Input filtering/cleaning, count/date parsing, data report, `load_clean` helper. |
| `features.py` | Caption embedders, the three detectors and creator feature extraction. |
| `scoring.py` | Reference percentiles, score aggregation, flags and assessments. |
| `manipulations.py` | Synthetic spike/deletion/content-replacement alterations used only on copies for training selection and evaluation. |
| `train.py` | Creator split, development model selection, model bundle and model report. |
| `infer.py` | `audit()` API and CSV inference entry point. |
| `evaluate.py` | Repeated altered-pool evaluation and report. |

## Outputs

- `anomaly_detection/data/clean.csv` — cleaned history.
- `anomaly_detection/data/embedding_cache.npz` — cached caption vectors (default backend).
- `anomaly_detection/models/auditor.joblib` — model bundle (forest, feature columns, references,
  held-out test creators, encoder backend, training data hash).
- `data/audit.csv` — per-creator scores, flags, evidence and assessment.
- `report/DATA_REPORT.md`, `report/MODEL_REPORT.md`, `report/EVALUATION_REPORT.md`.

## Limits

- A real viral run can look like inflation; a real break can look like deletion.
- Deleting the start or end of a creator's history leaves no gap and is usually missed.
- Captions that are short, emoji-only or mixed-language weaken content checks.
- The default embedding model is mainly English; only captions are analysed, not images or video.
- The hashing fallback (`--embedder hashing`) is much weaker and misses synonyms. The combined
  Campaign Auditor pipeline skips anomaly checks when the saved model uses that fallback.
- Small datasets are supported: creators below `MIN_POSTS` are marked not assessed, and reference
  pools fall back gracefully, but scores are noisy.
