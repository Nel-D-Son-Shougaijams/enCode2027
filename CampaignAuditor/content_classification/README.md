# Campaign Auditor — Content Classification

Scores how well each creator's captions fit a campaign brief and estimates the risk of touching
avoided topics. There is **no training step**: captions and brief topics are embedded, compared by
cosine similarity, and aggregated with recency weights and a stance check. The combined Campaign
Auditor flow in [`../README.md`](../README.md) calls this component; it can also be run on its own.

**Status:** logic is tested with a hashing stand-in encoder
(`CampaignAuditor/tests/test_content.py`). Accuracy on real captions and a real brief is not
validated; similarity finds the subject, while the stance pass is a second model that classifies
whether a post promotes or warns about an avoided topic.

## Run

Run these commands from `CampaignAuditor/`:

```text
python content_classification/prepare.py --input posts.csv
python content_classification/infer.py --data content_classification/data/clean.csv \
    --brief content_classification/data/example_brief.json
python content_classification/evaluate.py
```

Useful flags:

```text
prepare.py --input posts.csv --output data/clean.csv [--map source=target ...]
infer.py   --data data/clean.csv --brief brief.json [--config settings.json]
           [--output ../data/content_classification/content_fit] [--as-of DATE] [--hide-names]
evaluate.py --data data/clean.csv --brief brief.json --labels labels.csv
            [--config settings.json] [--report report/CONTENT_EVALUATION_REPORT.md]
            [--make-template N]
```

`--make-template N` writes N random captioned posts to the labels CSV (`post_id, caption_clean,
relevant, avoid`) and exits; fill in `relevant`/`avoid` with `0`/`1` before looking at scores, then
rerun without `--make-template`.

## Input and cleaning

`prepare.py` requires `post_id, user_id, date, caption` after optional `--map` renaming. Every other
column (including `username`/`creator_name`, `followers`, `platform`, engagement counts) is
discarded before loading. It drops missing IDs, duplicate `post_id` (last kept) and unreadable dates,
normalises captions by removing URLs and extra whitespace (keeping hashtags, emoji, case and
language), and writes:

- `content_classification/data/clean.csv` with only `post_id, user_id, date, caption,
  caption_clean`.
- `content_classification/data/clean.report.json` with row/removal counts.

`load_clean()` used by inference/evaluation also filters to those columns only.

## Brief format

The brief is JSON. At least one of these must be present:

- `desired_topics` — strings or `{"name": "...", "description": "..."}` objects
- `desired_keywords` — strings or objects
- `campaign_description` — free text

`avoid_topics` uses the same string/object format. `target_audience` and other fields such as
`budget`/`constraints` are accepted but not scored here. See
`content_classification/data/example_brief.json` for an example.

## Scoring

For each captioned post, `classifier.py` computes cosine similarity to the brief queries and each
avoided topic. Per creator:

- **`content_fit_score` (0–100):** recency-weighted mix of the share of posts above the relevance
  threshold and similarity strength.
- **`content_consistency_score` (0–100):** average on-topic share across blocks of consecutive posts
  (higher = steadier).
- **`avoid_topic_risk_score` (0–100):** recency-weighted share of posts matching an avoided topic
  (excluding posts the stance model clears as warnings), with a small-sample `n/(n+1)` dampener.
- **`topic_distribution` / `matched_topics`:** share of a creator's posts closest to each desired
  topic.
- **`evidence` / `assessment`:** quoted post IDs and captions supporting the scores, plus labels
  such as `Good campaign fit`, `Partial fit`, `Weak fit`, `Insufficient data` or
  `High avoid-topic risk - review`. Creators with fewer than `min_posts` captioned posts are marked
  `Insufficient data`.

`stance.py` runs a small zero-shot classifier on posts already matching an avoided topic and marks
them `warning`, `promoting`, `mention`, `unsure`, `skipped` or `unchecked`. If the model cannot
load, matches stay flagged (`unchecked`); nothing is silently cleared.

## Modules

| File | Responsibility |
|---|---|
| `config.py` | Default thresholds/settings, paths and logging; `load_settings` merges a JSON override. |
| `prepare.py` | Column filtering, caption cleaning, deduplication, clean CSV/report and `load_clean`. |
| `embeddings.py` | Sentence Transformers wrapper with a disk vector cache and test encoder hook. |
| `classifier.py` | Brief parsing, post similarities, recency weights, creator scoring and evidence. |
| `stance.py` | Optional zero-shot stance pass for posts that match avoided topics. |
| `infer.py` | Batch inference entry point writing JSON and flattened CSV. |
| `evaluate.py` | Post-level precision/recall and creator-ranking evaluation against hand labels. |

## Outputs and settings

Inference writes `data/content_classification/content_fit.json` and `.csv` by default (one row per
creator, with lists and dictionaries serialised in the CSV). `--hide-names` replaces creator IDs
with hashed aliases in the output only; quoted captions and post IDs may still identify creators.
Embedding cache files live in `content_classification/embeddings/`.

Override any key in `config.DEFAULTS` with `--config settings.json`, for example
`{"relevant_threshold": 0.4, "half_life_days": 60}`. Important keys: `model`, `relevant_threshold`,
`avoid_threshold`, `half_life_days`, `min_weight`, `avoid_saturation`, `chunk_size`,
`chunk_target`, `min_posts`.

Labels for `evaluate.py` need `post_id, relevant, avoid` columns; extra columns are ignored. The
report contains precision, recall, F1, average precision, false positives/negatives, and Spearman
correlation between creator `content_fit_score` and the share of labelled relevant posts.

## Limits

- The default model (`all-MiniLM-L6-v2`) is mainly English; swap to a multilingual model in settings
  for other languages.
- Similarity captures subject matter, not intent; stance checking is a second pass and can be
  unavailable, in which case matches stay flagged.
- Captions only: no images, audio or video.
- Thresholds are starting guesses; tune them on labelled posts and verify on a separate set.
