"""Load the saved model and predict the next 4 weeks.
   python infer.py                     (uses the stored weekly table)
   python infer.py --posts new.csv     (labels new posts first)"""
import argparse, os, sys
from pathlib import Path
import joblib
import pandas as pd
from prepare import find_columns, parse_dates
from train import H, forecast, load_table

PLANNER_DATA = Path(__file__).resolve().parents[1] / "BudgetPlanner" / "data"

def table_from_posts(path):
    """Label new posts with the saved topic model and return weekly counts plus post topics."""
    from bertopic import BERTopic
    header = list(pd.read_csv(path, nrows=0).columns)
    cols = find_columns(pd.DataFrame(columns=header), {})
    raw = pd.read_csv(path, usecols=list(dict.fromkeys(cols.values())), dtype=str)
    df = pd.DataFrame({new: raw[old] for new, old in cols.items()})
    df["date"] = parse_dates(df["created_at"])
    df["text"] = df["text"].fillna("").str.strip()
    df = df[df["date"].notna() & (df["text"] != "") & (df["date"] < pd.Timestamp.now(tz="UTC"))]
    if "post_id" in df:
        df = df.drop_duplicates("post_id")
    if df.empty:
        sys.exit("No usable posts in that file.")

    model = BERTopic.load("models/bertopic_model")
    ids, _ = model.transform(df["text"].tolist())
    names = model.get_topic_info().set_index("Topic")["Name"].to_dict()
    names[-1] = "unassigned"

    day = df["date"].dt.tz_localize(None).dt.normalize()
    week = day - pd.to_timedelta(day.dt.weekday, unit="D")
    first, last = week.min(), week.max()
    if day.min() > first: first += pd.Timedelta(weeks=1)      # drop partial weeks
    if day.max().weekday() < 6: last -= pd.Timedelta(weeks=1)
    topic = pd.Series([names[int(i)] for i in ids], index=df.index)
    table = pd.crosstab(week, topic).reindex(pd.date_range(first, last, freq="7D"), fill_value=0)
    post_topics = (df.assign(topic=topic)[["user_id", "date", "topic"]]
                   if "user_id" in df else None)
    return table, post_topics

def main():
    """Load the forecaster, label posts or reuse the weekly table, predict, and write planner handoffs."""
    p = argparse.ArgumentParser()
    p.add_argument("--posts", help="CSV of posts; must cover recent weeks without gaps")
    a = p.parse_args()
    if not os.path.exists("models/forecaster.joblib"):
        sys.exit("Run train.py first.")
    bundle = joblib.load("models/forecaster.joblib")
    if a.posts:
        table, post_topics = table_from_posts(a.posts)
    else:
        table, post_topics = load_table("data/weekly_topics.csv"), None
    table = table.reindex(columns=bundle["topics"], fill_value=0)
    need = max(bundle["window"], 4)
    if len(table) < need:
        sys.exit(f"Need at least {need} full weeks of posts, got {len(table)}.")

    Y = table.to_numpy(float)
    pred = forecast(bundle, Y, len(Y) - 1)
    dates = pd.date_range(table.index[-1] + pd.Timedelta(weeks=1), periods=H, freq="7D")
    weekly = pd.DataFrame(pred.round(1), index=dates.date, columns=bundle["topics"])
    now, then = Y[-4:].mean(axis=0), pred.mean(axis=0)
    rank = pd.DataFrame({"topic": bundle["topics"], "recent": now.round(1), "predicted": then.round(1),
                         "growth_percent": ((then + 1) / (now + 1) * 100 - 100).round(1)})
    rank = rank.sort_values("growth_percent", ascending=False)
    PLANNER_DATA.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(PLANNER_DATA / "trend_predictions.csv", index_label="week_start")
    pd.DataFrame({
        "topic": bundle["topics"],
        "predicted_growth": ((then + 1) / (now + 1)).round(4),
    }).sort_values("predicted_growth", ascending=False).to_csv(PLANNER_DATA / "trends.csv", index=False)
    if a.posts:  # remove or replace the previous run's post-topic handoff
        target = PLANNER_DATA / "post_topics.csv"
        if post_topics is not None:
            post_topics.to_csv(target, index=False)
        else:
            target.unlink(missing_ok=True)
    print(f"Model: {bundle['name']}, test miss {bundle['test_miss']:.0%}\n")
    print(weekly.to_string(), "\n")
    print(rank.to_string(index=False))

if __name__ == "__main__":
    main()
