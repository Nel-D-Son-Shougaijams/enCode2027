"""Final test on posts after the last cutoff. Run once, after all model choices are made."""
import argparse, hashlib, json, pathlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from common import (build_examples, creator_is_unseen, interval, log, read_clean, to_views)

PLANNER_DATA = Path(__file__).resolve().parents[1] / "BudgetPlanner" / "data"


def metrics(part, pred, lo, hi):
    """Compute accuracy, coverage and width metrics for a prediction slice."""
    y = part.y.to_numpy()
    mean_base = np.log((part.mean_recent + 1) / (part.usual + 1)).to_numpy()
    views = to_views(pred, part.usual)
    return {"n": len(part), "creators": part.user_id.nunique(),
            "MAE": np.abs(y - pred).mean(), "RMSE": np.sqrt(((y - pred) ** 2).mean()),
            "bias": (pred - y).mean(),
            "MAE usual (median)": np.abs(y).mean(), "MAE recent average": np.abs(y - mean_base).mean(),
            "median abs % error": np.median(np.abs(views - part.actual) / np.maximum(part.actual, 1)) * 100,
            "80% coverage": ((y >= lo) & (y <= hi)).mean(),
            "mean width (log)": (hi - lo).mean(),
            "mean width (raw)": (to_views(hi, part.usual) - to_views(lo, part.usual)).mean()}


def plan_test(df, ex, pred, budget, price_per_1k):
    """One post per creator. Prices are SIMULATED from followers."""
    if "followers" not in df or df.followers.isna().all():
        return ["NOT TESTED: no `followers` column."]
    followers = df.dropna(subset=["followers"]).drop_duplicates("user_id", keep="first").set_index("user_id").followers
    t = ex.assign(pred_views=to_views(pred, ex.usual)).drop_duplicates("user_id", keep="first").copy()
    t["followers"] = t.user_id.map(followers)
    t = t[t.followers > 0]
    if t.empty:
        return ["NOT TESTED: no test creator has a follower count."]
    t["price"] = t.followers / 1000 * price_per_1k
    if t.price.sum() <= budget:
        return [f"NOT INFORMATIVE: the budget buys all {len(t)} creators (simulated cost {t.price.sum():,.0f}), "
                "so every strategy picks the same set. Use a smaller --budget or more creators."]
    out = [f"Budget ₹{budget:,.0f}; SIMULATED price ₹{price_per_1k} per 1,000 followers; {len(t)} creators.", "",
           "| Strategy | Creators | Spend (₹) | Real total |", "|---|---|---|---|"]
    for name, key in [("Model: predicted per rupee", t.pred_views / t.price),
                      ("No model: usual per rupee", t.usual / t.price),
                      ("Most followed", t.followers)]:
        spent, picks = 0.0, []
        for i in key.sort_values(ascending=False).index:
            if spent + t.price[i] <= budget:
                spent += t.price[i]
                picks.append(i)
        out.append(f"| {name} | {len(picks)} | {spent:,.0f} | {t.actual[picks].sum():,.0f} |")
    out += ["", "Follower counts may have been recorded after the test posts. One window only; not proof."]
    return out


def main():
    """Evaluate the saved model on the held-out test period and write the report."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/clean.csv")
    p.add_argument("--model", default="models/influencer_intel.joblib")
    p.add_argument("--report", default="report/EVALUATION_REPORT.md")
    p.add_argument("--variant", default="history", choices=["history", "caption"])
    p.add_argument("--export-llm", type=int, metavar="N", help="write N anonymous LLM prompts and stop")
    p.add_argument("--llm-predictions", help="CSV: post_id,predicted_value")
    p.add_argument("--budget", type=float, default=1_000_000)
    p.add_argument("--price-per-1k", type=float, default=300)
    a = p.parse_args()

    b = joblib.load(a.model)
    if hashlib.sha256(open(a.data, "rb").read()).hexdigest() != b["data_sha256"]:
        raise SystemExit("Data differs from the training file; retrain before evaluating.")
    df = read_clean(a.data, include_followers=True)
    start = pd.Timestamp(b["cutoffs"][2])
    ex = build_examples(df, b["metric"])
    ex = ex[ex.date >= start].reset_index(drop=True)
    short = build_examples(df, b["metric"], max_history=3)
    short = short[short.date >= start].reset_index(drop=True)
    if ex.empty:
        marker = pathlib.Path(a.model).with_suffix(".test_viewed")
        runs = int(marker.read_text()) + 1 if marker.exists() else 1
        marker.write_text(str(runs))
        lines = ["# Evaluation report", "",
                 f"Test period starts {start.date()}. Model: {b['variants'].get(a.variant, {}).get('name', '')} "
                 f"({a.variant}). Metric: {b['metric']}.", "",
                 "NOT TESTED: no test-period examples.", ""]
        pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        open(a.report, "w").write("\n".join(lines) + "\n")
        log.info("Wrote %s", a.report)
        return

    if a.export_llm:
        sample = ex.sample(min(a.export_llm, len(ex)), random_state=0)
        PLANNER_DATA.mkdir(parents=True, exist_ok=True)
        with open(PLANNER_DATA / "llm_prompts.jsonl", "w") as f:
            for r in sample.itertuples():
                h = df[(df.user_id == r.user_id) & (df.date < r.date)].tail(10)
                cols = [c for c in ("views", "likes", "comments", "shares") if c in h]
                past = json.loads(h[["date"] + cols].to_json(orient="records", date_format="iso"))
                f.write(json.dumps({"post_id": r.post_id, "prompt":
                        f"A creator's previous posts: {json.dumps(past)}. Their next post is on {r.date.date()}. "
                        f"Guess its {b['metric']}. Reply with one number only."}) + "\n")
        log.info("Wrote %s (history variant information only)", PLANNER_DATA / "llm_prompts.jsonl")
        return

    v = b["variants"].get(a.variant)
    if v is None:
        raise SystemExit(f"Variant {a.variant} was not trained.")

    def predict(frame):
        """Predict and attach conformal bounds for a feature slice."""
        pred = v["model"].predict(frame[v["features"]])
        return (pred, *interval(v, pred, frame.n_history))

    unseen = lambda f: f.user_id.map(lambda u: creator_is_unseen(u, b["unseen_fraction"]))
    known = lambda f: f.user_id.isin(b["train_creators"])
    groups = {"All test posts": ex, "Known creators": ex[known(ex)],
              "Unseen creators (held out)": ex[unseen(ex)],
              "Unseen creators, 3 previous posts": short[unseen(short)],
              "Other creators new after training": ex[~known(ex) & ~unseen(ex)]}
    results = {}
    for name, part in groups.items():
        results[name] = metrics(part, *predict(part)) if len(part) else None

    marker = pathlib.Path(a.model).with_suffix(".test_viewed")
    runs = int(marker.read_text()) + 1 if marker.exists() else 1
    marker.write_text(str(runs))

    lines = ["# Evaluation report", "",
             f"Test period starts {start.date()}. Model: {v['name']} ({a.variant}). Metric: {b['metric']}.",
             f"Times this model file has been tested: {runs}. Changing the model after reading results spoils the test.",
             "MAE, RMSE, bias and width (log) are in log-ratio units.", ""]
    for name, m in results.items():
        lines += [f"## {name}", ""]
        if m is None:
            lines += ["NOT TESTED: no examples.", ""]
            continue
        lines += ["| Measure | Value |", "|---|---|"]
        lines += [f"| {k} | {val if isinstance(val, int) else f'{val:,.4f}'} |" for k, val in m.items()]
        if m["n"] < 100:
            lines += ["", "Small sample: treat these numbers as noisy."]
        lines += [""]
    m = results["All test posts"]
    best_base = min(m["MAE usual (median)"], m["MAE recent average"])
    lines += ["## Verdict", "",
              f"- Beats both simple baselines on MAE: {'YES' if m['MAE'] < best_base else 'NO'} "
              f"(improvement {100 * (1 - m['MAE'] / best_base) if best_base else 0:.1f}%)",
              f"- Overall coverage: {m['80% coverage']:.1%} (target about 80%; an average, not a per-post promise)",
              "", "## Language-model baseline", ""]
    if a.llm_predictions:
        header = pd.read_csv(a.llm_predictions, nrows=0).columns
        missing = [c for c in ("post_id", "predicted_value") if c not in header]
        if missing:
            raise SystemExit(f"LLM predictions file is missing columns {missing}. Found {list(header)}")
        llm = pd.read_csv(a.llm_predictions, usecols=["post_id", "predicted_value"],
                          dtype={"post_id": str}).dropna()
        j = ex.merge(llm, on="post_id")
        j = j[j.predicted_value >= 0]
        if len(j):
            guess = np.log((j.predicted_value + 1) / (j.usual + 1))
            lines += [f"Same {len(j)} posts: model MAE {np.abs(j.y - predict(j)[0]).mean():.4f}, "
                      f"language model MAE {np.abs(j.y - guess).mean():.4f}"]
        else:
            lines += ["NOT TESTED: no post_id matched."]
    else:
        lines += ["NOT TESTED: run --export-llm, collect guesses, pass --llm-predictions."]
    lines += ["", "## Plan test", ""] + plan_test(df, ex, predict(ex)[0], a.budget, a.price_per_1k)
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    open(a.report, "w").write("\n".join(lines) + "\n")
    log.info("Wrote %s", a.report)


if __name__ == "__main__":
    main()
