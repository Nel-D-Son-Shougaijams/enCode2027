# Spend It Right Assistant

Local web chat that uploads a posts CSV, runs the unified inference pipeline, plans a campaign with
Budget Planner, and lets you revise the brief, budget, excluded or required creators. It uses a
local Ollama model only to turn chat messages into structured JSON; money parsing and all numbers
come from code and the planners.

## Start

From the project root:

```text
python -m pip install -r requirements.txt
python main.py
```

Then open <http://127.0.0.1:8000>. `python assistant/app.py` also works.

Ollama must be running locally (default `http://127.0.0.1:11434`) with the selected model
(default `qwen3:1.7b`). Hardware mode, model name and Ollama address can be changed under **Advanced
settings**. `npu` falls back to CPU; `gpu` reports what Ollama actually loaded and falls back to CPU
if the GPU start fails.

## Before the first plan

Train the model pipelines once so inference has models to load:

```text
python pipeline/train_all.py --input path/to/posts.csv --brief path/to/brief.json
```

`infer_all.py` needs the Trend Scout models (`trend/models/bertopic_model` and
`trend/models/forecaster.joblib`) and Influencer Intel model. Campaign Auditor content
classification is embedding-based and runs without training; the anomaly model is optional (missing
it gives `Not checked`). The assistant's `/train` endpoint can also run `train_all.py` after a
dataset is uploaded and a campaign has been described.

## How it works

1. **Upload** a CSV with a `user_id` column. Required for full inference: `post_id, user_id, date,
   caption, views`; `followers` is required by the planner; `likes, comments, shares` are optional.
   All other columns (including `username`/`creator_name`) are not passed downstream.
2. `anonymise` runs in `assistant/private/`: `user_id` values and `@handles` in captions are
   replaced with stable aliases. Values from extra columns (including `username`/`creator_name`, if
   present) are used only to scrub those strings from captions and then dropped; only the post
   columns (`post_id, user_id, date, caption, views, likes, comments, shares`) are written to
   `assistant/private/posts.csv`. The original ID mapping is saved to
   `assistant/private/posts_names.json` and is never uploaded. `followers` is used only to write
   `assistant/private/creators.csv` for the planner. If there are no valid follower counts, the
   planner refuses to price creators instead of guessing.
3. On chat, the Ollama model returns JSON with intent, campaign description, desired/avoided topics,
   target audience and any creator IDs mentioned in the message. Budget amounts are extracted by
   regex code, not by the model.
4. If the topic list changed (or on a new campaign), the app runs
   `pipeline/infer_all.py --input ... --brief ... --output-dir runs/<timestamp>/.../pipeline_data`.
   The pipeline saves the planner handoffs under `BudgetPlanner/data/`; the app reads those files,
   then deletes the heavy `pipeline_data` intermediates from the run folder. It runs
   `BudgetPlanner/planner.py` against the handoffs.
5. Plans are shown in the page, including rejected creators, reasons, where agents disagreed, and
   what could prove the plan wrong. **Approve plan** saves the current plan to
   `assistant/runs/approved.json`.

Changing only budget, excluded creators or required creators reuses the existing agent handoff files
and reruns only the planner. Asking "why not creator ID" runs the planner's `--why-not` explanation.

## Brief and budget examples

- "We are launching a sunscreen for college students with ₹10 lakh"
- "Cut the budget to ₹6,00,000"
- "Avoid gambling and politics"
- Budget inputs accept forms such as `₹10 lakh`, `6 lakh`, `₹10,00,000`, `10 crore` or `budget 500000`.

## Files and outputs

- `assistant/private/` — private uploaded posts, name mapping and creator follower file.
- `BudgetPlanner/data/` — the single saved set of handoff files used by the planner.
- `assistant/runs/<timestamp>/<nanos>/` — per-request `brief.json` and `plan/` outputs (small).
  Heavy `pipeline_data/` intermediates are deleted after a successful agent run; a failed run may
  leave its work folder for debugging. `assistant/runs/approved.json` stores the approved plan.

Use `python pipeline/cleanup.py` to preview old intermediate data or the assistant's failed work
folders; add `--yes` to delete, and `--private` to also remove uploaded private data.
- `assistant/app.py` — HTTP server, anonymisation, handoff discovery and chat flow.
- `assistant/llm.py` — Ollama client and hardware fallback reporting.
- `assistant/index.html` — browser interface.
- `assistant/test_assistant.py` — unit tests with fake Ollama replies and temporary files; it does
  not run the heavy pipelines.

Run the assistant tests with:

```text
python assistant/test_assistant.py
```

## Endpoints

- `GET /` — interface; `GET /state` — current brief, plan and hardware status.
- `POST /upload` — `{"csv": "..."}`.
- `POST /chat` — `{"message": "..."}`.
- `POST /settings` — `{"mode": "auto|cpu|gpu|npu", "model": "...", "host": "http://..."}`.
- `POST /train` — run training for the uploaded dataset and current brief.
- `POST /approve` — save the current plan.

Only localhost `Host` headers are accepted, and POST requests must be JSON.
