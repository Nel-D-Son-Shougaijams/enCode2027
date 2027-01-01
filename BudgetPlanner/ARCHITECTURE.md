# Architecture
    Trend Scout ─┐
    Intel ───────┼─> inputs.py -> scoring.py -> optimizer.py -> constraints.py (re-check) -> planner.py
    Auditor ─────┘                                                        explain.py ─┘
- The planner only reads the agents' files. `evaluate.py` runs their scripts on date-truncated posts.
- `optimizer.py` needs only id, followers, cost and value, so it can be tested alone.
- `assistant/app.py` is that chat layer: it translates approved message intents into planner arguments and quotes values from `plan.json`.
- `pipeline/infer_all.py` writes each agent's handoff into `BudgetPlanner/data/` so the planner can run from one place.
