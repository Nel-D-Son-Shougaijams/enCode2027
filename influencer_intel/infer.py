"""Predict each creator's next post from their history."""
import argparse, hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from common import (MIN_HISTORY, WINDOW, history_features, interval, log, post_features, read_clean, to_views)

PLANNER_DATA = Path(__file__).resolve().parents[1] / "BudgetPlanner" / "data"


def main():
    """Predict each creator's next post from history and write the planner handoff."""
    p = argparse.ArgumentParser()
    p.add_argument("--history", required=True, help="cleaned CSV (run prepare.py first)")
    p.add_argument("--model", default="models/influencer_intel.joblib")
    p.add_argument("--output", default=str(PLANNER_DATA / "intel.csv"))
    p.add_argument("--as-of", help="planned publish time; default is one day after the newest post in the file")
    p.add_argument("--plans", help="optional CSV: user_id,caption[,date]")
    p.add_argument("--hide-names", action="store_true", help="pseudonymise creator IDs in the output")
    a = p.parse_args()

    b = joblib.load(a.model)  # only load model files you made yourself
    df = read_clean(a.history)
    metric = b["metric"]
    default = pd.to_datetime(a.as_of, utc=True) if a.as_of else df.date.max() + pd.Timedelta(days=1)
    plans = {}
    if a.plans:
        header = pd.read_csv(a.plans, nrows=0).columns
        if "user_id" not in header:
            raise SystemExit(f"Plans file is missing user_id. Found {list(header)}")
        use = [c for c in ("user_id", "caption", "date") if c in header]
        for r in pd.read_csv(a.plans, usecols=use, dtype={"user_id": str}).to_dict("records"):
            plans[r["user_id"]] = r

    out = []
    for uid, g in df.groupby("user_id"):
        plan = plans.get(uid, {})
        when = pd.Timestamp(plan["date"]) if pd.notna(plan.get("date")) else default
        when = when.tz_localize("UTC") if when.tzinfo is None else when
        h = g[g.date < when].tail(WINDOW)
        if a.hide_names:
            uid_out = "creator_" + hashlib.sha256(uid.encode()).hexdigest()[:8]
        else:
            uid_out = uid
        row = {"user_id": uid_out, "metric": metric, "history_posts": len(h)}
        if len(h) < MIN_HISTORY:
            row["status"] = f"insufficient history (need {MIN_HISTORY})"
            out.append(row)
            continue
        usual = float(np.median(h[metric])) if len(h) else 0.0
        has_caption = isinstance(plan.get("caption"), str) and "caption" in b["variants"]
        v = b["variants"]["caption" if has_caption else "history"]
        f = history_features(h, when, metric)
        f.update(post_features(plan.get("caption"), when))
        if pd.isna(plan.get("date")) and not a.as_of:  # publish time unknown: do not invent one
            f.update(hour_utc=np.nan, weekday=np.nan)
        pred = v["model"].predict(pd.DataFrame([f])[v["features"]])
        lo, hi = interval(v, pred, [len(h)])
        views = lambda y: float(to_views(y, usual)[0])
        rel = lambda y: views(y) / usual - 1 if usual > 0 else np.nan
        row.update(usual_performance=usual, predicted_relative_performance=rel(pred),
                   predicted_performance=views(pred), lower_bound=rel(lo), upper_bound=rel(hi),
                   lower_estimate=views(lo), upper_estimate=views(hi), status="ok")
        out.append(row)

    cols = ["user_id", "usual_performance", "predicted_relative_performance",
            "predicted_performance", "lower_bound", "upper_bound", "lower_estimate", "upper_estimate",
            "metric", "history_posts", "status"]
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).reindex(columns=cols).to_csv(a.output, index=False)
    log.info("Wrote %d creators to %s", len(out), a.output)


if __name__ == "__main__":
    main()
