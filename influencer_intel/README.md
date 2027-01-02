# Influencer Intel

Predicts each creator's next post relative to their usual performance (median of up to the last 10
posts), with an 80% conformal range.

**Status:** code is tested with synthetic data in `tests/test_pipeline.py`; it has not been validated
on a real dataset yet.

Run the commands below from this folder (`influencer_intel/`).

## Run

```text
python -m pip install -r requirements.txt   # or install the root requirements.txt
python prepare.py --input posts.csv          # --map view_count=views  --dayfirst
python train.py                              # model + report/MODEL_REPORT.md
python infer.py --history data/clean.csv --hide-names   # -> ../BudgetPlanner/data/intel.csv
python evaluate.py                           # LAST: final test on held-out dates
python tests/test_pipeline.py                # software tests on synthetic data
```

Options:

- `--metric likes` on `prepare.py` and `train.py` if you want to model likes instead of views.
- `train.py --cutoffs 2025-04-01 2025-05-01 2025-06-01` for explicit validation/calibration/test
  start dates.
- `infer.py --plans plans.csv --as-of 2025-07-01` where `plans.csv` has
  `user_id,caption[,date]`.
- `--hide-names` replaces creator IDs with stable pseudonyms in inference output. Do not use it for
  files consumed by Budget Planner; planner joins on the original IDs.

LLM baseline: `python evaluate.py --export-llm 100` writes anonymous prompts to
`../BudgetPlanner/data/llm_prompts.jsonl`. Send them to a model, save `post_id,predicted_value` as a
CSV, then run `python evaluate.py --llm-predictions guesses.csv`.

Unified commands: `python pipeline/train_all.py` runs this training step and
`python pipeline/infer_all.py` runs inference, saving the same planner handoff.

## Input

Required: `post_id, user_id, date, views`.
Optional: `caption, likes, comments, shares, followers`.

Any other columns (including `username` and `creator_name`) are ignored and dropped before training
or inference. Counts such as `1,200`, `12K` and `3.4M` are parsed for engagement columns; invalid
values stay blank rather than being guessed. `followers` is not a model feature and is only read by
`evaluate.py` for its pricing simulation; training and inference do not load it.

## Design

- Strictly chronological split: train, validation (model choice), calibration (interval width),
  test.
- 20% of creators (by a stable hash of `user_id`) are held out from fitting as unseen creators.
- History is strictly earlier than the target post. Three-post histories are also added to training.
- Split conformal ranges, with a separate width bucket for 3-4 post histories.
- Output columns: `predicted_relative_performance`, `lower_bound`, `upper_bound` are fractions
  (0.2 = +20%); `usual_performance`, `predicted_performance`, `lower_estimate`, `upper_estimate` are
  raw counts.
- Output path defaults to `../BudgetPlanner/data/intel.csv`; pass `--output` to write elsewhere.

## Outputs

- `data/clean.csv` — cleaned post history.
- `report/DATA_REPORT.md` — cleaning summary and quality notes.
- `models/influencer_intel.joblib` — trained model bundle.
- `report/MODEL_REPORT.md` — model selection and calibration report.
- `report/EVALUATION_REPORT.md` — final test report (written by `evaluate.py`).
- `../BudgetPlanner/data/intel.csv` — planner handoff with `user_id, predicted_performance,
  lower_estimate, upper_estimate, ...`.
- `../BudgetPlanner/data/llm_prompts.jsonl` — only when `evaluate.py --export-llm` is used.

## Code map

| File | Responsibility |
|---|---|
| `common.py` | Column-filtered loading, date/count parsing, history and caption features, splits and conformal helpers. |
| `prepare.py` | Cleans raw posts to allowed columns, parses metrics/dates and writes the data report. |
| `train.py` | Chronological split, candidate selection on validation, conformal calibration and model bundle/report. |
| `infer.py` | Predicts each creator's next post from history (with optional planned caption/date) and writes the planner handoff. |
| `evaluate.py` | One-time held-out test metrics, LLM-baseline comparison, simulated plan test and report. |
| `tests/test_pipeline.py` | Leakage, conformal-rank and end-to-end synthetic tests. |

## Limits

- Coverage of about 80% is an average over cases; drift or very different new creators can break it.
- Engagement counts are collection-time snapshots, so history can contain information from after the
  target date and recent posts can look weaker.
- The model predicts one next post; several planned posts are not forecast separately.
- The saved model is fitted on data up to the calibration start; it does not learn from test posts.
- There is no minimum creator, example, or date-range requirement. Very small datasets are trained
  on all available examples, including creators with no earlier posts.
