# Trend Scout

Builds weekly topic counts from post text, fits a BERTopic model and a sliding-window forecaster, and
writes topic-growth predictions for Budget Planner.

Run the commands below from this folder (`trend/`).

## Pipeline

```text
python prepare.py ../Data/testData1.csv
python topics.py
python train.py data/weekly_topics.csv
python infer.py --posts data/clean.csv
```

- `prepare.py` cleans any CSV you pass to it and writes `data/clean.csv`, with rejected rows in
  `data/rejected.csv`. It accepts `--output`, `--cutoff`, `--date` and `--text`.
- `topics.py` fits BERTopic on the cleaned posts, labels every post, and writes the weekly topic
  tables. By default it reads `data/clean.csv` and writes beside it; pass `--input` and
  `--output-dir` to keep training data elsewhere. This is the training-time topic-model step.
- `train.py` trains and validates the 4-week forecaster for every topic in the weekly table.
- `infer.py --posts new.csv` loads the **saved** BERTopic model to label new posts and the saved
  forecaster to predict the next 4 weeks. `infer.py` without `--posts` uses the stored
  `data/weekly_topics.csv` instead. Inference does not refit either model.

The unified command `python pipeline/train_all.py --input posts.csv --brief brief.json` runs the
cleaning, topic and forecaster training steps for you. Its cleaned/topic tables stay in the chosen
`--output-dir` instead of being copied into `trend/data/`. `python pipeline/infer_all.py` calls
`infer.py --posts` with the supplied data and writes the planner handoff directly to
`BudgetPlanner/data/`.

## Inputs

A CSV with:

- required: a date/timestamp column and a text or caption column. `date`, `created_at`, `caption`,
  `text`, `content` and common aliases are recognised.
- optional: `post_id`, `platform`, `user_id`. `user_id` is needed for the planner's
  `post_topics.csv` handoff.

There is no minimum row or week count. Small datasets fall back to a single topic and a simple
forecasting rule when there are not enough posts or full weeks for the normal split and sliding
windows. Inference needs at least as many full weeks as the saved model's history window.

## Outputs

- `data/clean.csv`, `data/rejected.csv` — cleaned and rejected posts.
- `data/posts_with_topics.csv`, `data/weekly_topics.csv` — labelled posts and weekly topic counts.
- `models/bertopic_model/` — saved BERTopic model.
- `models/forecaster.joblib` — saved forecasting model.
- `report/weekly_topics.png` — topic-count chart.
- `report/validation.csv` — model/window validation results.
- `BudgetPlanner/data/trends.csv` — `topic,predicted_growth` (growth is a ratio; 1 = flat).
- `BudgetPlanner/data/trend_predictions.csv` — weekly predicted counts for the next 4 weeks.
- `BudgetPlanner/data/post_topics.csv` — `user_id,date,topic`, when `user_id` is available in the
  input. It is removed on a new `--posts` inference if the new data has no `user_id`.

Dependencies are listed in `requirements.txt` at the project root. BERTopic and Sentence
Transformers download their models on first use, so the first run needs internet access.
