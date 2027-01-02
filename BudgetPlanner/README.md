# Budget Planner

Chooses creators and post counts with a mixed-integer optimizer. No language model picks creators or
calculates prices; the planner reads the agents' prediction files and applies explicit rules.

Run the commands below from this folder (`BudgetPlanner/`).

## Run

```text
python -m pip install -r requirements.txt   # or install the root requirements.txt
python tests/test_planner.py
python planner.py --brief data/example/brief.json --data-dir data/example --out data/predictions/base
python planner.py --brief data/example/brief.json --data-dir data/example --budget 600000 \
    --out data/predictions/600k --compare data/predictions/base/plan.json
```

Other options: `--min-creators 6`, `--max-posts 2`, `--exclude ID`, `--require ID`,
`--why-not ID`, `--config settings.json`. Each plan needs a new `--out` directory; existing plans are
never overwritten. `data/example/` is invented data, not real creator data.

To plan from the files written by unified inference:

```text
python planner.py --brief path/to/brief.json \
    --creators path/to/creators.csv \
    --intel data/intel.csv \
    --auditor data/auditor/all_creators.csv \
    --trends data/trends.csv \
    --post-topics data/post_topics.csv \
    --out data/predictions/latest
```

`--data-dir` is a shortcut when one folder contains `creators.csv`, `intel.csv`, `auditor.csv`,
`trends.csv` and `post_topics.csv`. The assistant app passes the explicit file flags instead.

## Inputs (matched on `user_id`)

| File | Comes from | Needed columns |
|---|---|---|
| `creators.csv` | you / the assistant upload | `user_id, followers`. Followers may be numeric or strings like `12K`, `1.2M`. Extra columns (including `username`) are ignored and never read. |
| `intel.csv` | Influencer Intel `infer.py` | `user_id`, `usual_performance`, `predicted_performance`, `lower_estimate`, `upper_estimate` |
| `auditor.csv` | Campaign Auditor combined output | `user_id`, `content_fit_score`, `avoid_topic_risk_score`, `anomaly_assessment` |
| `trends.csv` | Trend Scout `infer.py` | `topic`, `predicted_growth` (ratio, 1 = flat) |
| `post_topics.csv` | Trend Scout `topics.py` / `infer.py` | `user_id`, `topic`, `date` |

Notes:

- The planner writes all of its handoffs to `BudgetPlanner/data/` by default: `intel.csv`,
  `auditor/all_creators.csv`, `trends.csv`, `trend_predictions.csv` and (when `user_id` exists)
  `post_topics.csv`. Copy or pass these files explicitly if you use files from another location.
- Do not use `--hide-names` in the upstream agents: IDs must match across files.
- Campaign Auditor and Trend Scout must be run with the same campaign brief and dataset as Intel.
- If the anomaly model has not been trained, Auditor's `anomaly_assessment` is `Not checked`; the
  planner accepts it (credibility 0.8) and records a plan-level risk saying anomaly checks were
  skipped. If both Trend Scout files are missing, the planner logs a warning and plans without trend
  alignment; if only one is present it also disables trends.
- `anomaly_assessment` must be one of `Normal`, `Needs review`, `Highly suspicious`,
  `Not enough data` or `Not checked`. Unknown values stop the planner with an error.

## Outputs

- `<out>/plan.json` — full plan, rejected creators, constraint checks, explanations, disagreements
  and risks.
- `<out>/plan.csv` — chosen creators (by `user_id`), posts, costs, expected performance, bounds and
  rationale. No username fields are written.
- `<out>/rejected.csv` — every non-selected creator and the reason.
- `data/predictions/` — default destination for plans.
- `report/` — evaluation reports.

## Code map

| File | Responsibility |
|---|---|
| `config.py` | Default rates, limits, scoring weights and `load_config()` merging JSON/brief/CLI overrides. |
| `inputs.py` | Reads only required/optional CSV columns, validates IDs/uniqueness and parses count strings. |
| `scoring.py` | Builds one candidate row per creator: eligibility, risk-adjusted value, trend alignment, conflicts. |
| `optimizer.py` | SciPy/HiGHS mixed-integer model selecting creators and post counts; raises `Infeasible`. |
| `constraints.py` | Rate-card lookup, config validation and independent checks of a finished plan. |
| `planner.py` | Main load → score → optimise → validate → explain → save pipeline and CLI. |
| `explain.py` | Rationales, risk notes, why-not analysis, constraint what-ifs and agent-conflict settlements. |
| `baselines.py` | Simple most-followed comparison strategy used by evaluation. |
| `evaluate.py` | Historical replay of the planner, ablations and altered-pool scenarios, writing reports. |
| `tests/test_planner.py` | Optimizer/rule tests against brute force and edge cases. |

## Evaluation

Put this folder next to `influencer_intel` and `CampaignAuditor`, install their requirements, then:

```text
python evaluate.py --posts posts.csv --creators creators.csv --brief brief.json \
    --dates D1 D2 D3 D4 D5
```

Evaluation work goes in `data/eval_work/`, reports in `report/EVALUATION_REPORT.md`. Trend files for
historical dates go in `data/trends/<YYYY-MM-DD>/` (`trends.csv` and `post_topics.csv`). The
evaluation retrains the agents afresh for each date, so it takes a while and needs enough history
and creators for training.
