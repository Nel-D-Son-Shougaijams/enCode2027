"""80/20 test of Influencer Intel: train on older posts, predict the newer ones, compare.

    python holdout_test.py path/to/posts.csv            (a CSV file or a folder of CSVs)
    python holdout_test.py data --llm-posts 0           (skip the language model)
Needs train_large.py and influencer_intel/ beside it. Your data and saved models are not changed.
"""
import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

import train_large as big

ROOT = Path(__file__).resolve().parent
INTEL = ROOT / "influencer_intel"
OUT = ROOT / "outputs" / "holdout"


def run(script, *args):
    if subprocess.call([sys.executable, str(INTEL / script), *map(str, args)], cwd=INTEL):
        raise SystemExit(f"{script} failed (see above)")


def ask_llm(a, history, when):
    """The language model sees the same past posts, never the answer."""
    cols = [c for c in ("date", "views", "likes", "comments", "shares") if c in history]
    past = history[cols].assign(date=history.date.dt.strftime("%Y-%m-%d")).to_json(orient="records")
    body = {"model": a.llm_model, "stream": False, "think": False, "options": {"temperature": 0, "seed": 0},
            "format": {"type": "object", "properties": {"views": {"type": "number"}}, "required": ["views"]},
            "prompt": f"A creator's previous posts, oldest first: {past}\nTheir next post is published on "
                      f"{when:%Y-%m-%d}. Predict its view count."}
    req = urllib.request.Request(a.ollama + "/api/generate", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        value = float(json.loads(json.load(r)["response"])["views"])
    return value if np.isfinite(value) and value >= 0 else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--map", nargs="*", default=[], help="yourname=expectedname")
    p.add_argument("--chunk-rows", type=int, default=50_000)
    p.add_argument("--creator-rows", type=int, default=100_000)
    p.add_argument("--llm-posts", type=int, default=200, help="test posts the language model also guesses")
    p.add_argument("--llm-model", default="qwen3:4b")
    p.add_argument("--ollama", default="http://127.0.0.1:11434")
    a = p.parse_args()
    a.mapping = dict(m.lower().split("=", 1) for m in a.map)
    a.topic_rows = 1000                      # not used here
    source = Path(a.data).resolve()
    files = sorted(source.glob("*.csv")) if source.is_dir() else [source]
    if not files or not all(f.is_file() for f in files):
        raise SystemExit(f"No CSV files found at {source}")

    OUT.mkdir(parents=True, exist_ok=True)
    big.WORK = OUT
    big.read_all(a, files)                   # sample of creators, duplicates removed, names hidden
    clean = OUT / "clean.csv"
    run("prepare.py", "--input", OUT / "creator_sample.csv", "--output", clean, "--report", OUT / "data.md")

    sys.path.insert(0, str(INTEL))
    from common import build_examples, creator_is_unseen, interval, read_clean, to_views
    df = read_clean(clean)
    cutoff = df.date.quantile(0.8)           # split by DATE, never at random
    older = df[df.date < cutoff]
    older.to_csv(OUT / "train80.csv", index=False, date_format="%Y-%m-%dT%H:%M:%S.%f%z")
    val, cal = older.date.quantile(0.75), older.date.quantile(0.90)
    model_path = OUT / "model80.joblib"
    run("train.py", "--data", OUT / "train80.csv", "--model", model_path, "--report", OUT / "model.md",
        "--cutoffs", val.tz_localize(None).isoformat(), cal.tz_localize(None).isoformat(),
        cutoff.tz_localize(None).isoformat())

    bundle = joblib.load(model_path)
    ex = build_examples(df, "views")
    test = ex[(ex.date >= cutoff) & (ex.n_history >= 3)].reset_index(drop=True)
    if test.empty:
        raise SystemExit("No test post has 3 earlier posts by the same creator.")
    v = bundle["variants"]["history"]
    pred = v["model"].predict(test[v["features"]])
    lo, hi = interval(v, pred, test.n_history)
    test = test.assign(model=pred, average=np.log((test.mean_recent + 1) / (test.usual + 1)),
                       usual_only=0.0, inside=(test.y >= lo) & (test.y <= hi))

    def error(part, name):
        return float(np.abs(part.y - part[name]).mean())

    unseen = test[test.user_id.map(lambda u: creator_is_unseen(u, bundle["unseen_fraction"]))]
    lines = ["# 80/20 test: Influencer Intel", "",
             f"Train: posts before {cutoff.date()}. Test: {len(test):,} later posts from "
             f"{test.user_id.nunique():,} creators, each predicted using only that creator's earlier posts.",
             f"Test posts skipped (fewer than 3 earlier posts): {(df.date >= cutoff).sum() - len(test):,}.",
             "Error = mean absolute error of log(views / usual). Lower is better.", "",
             "| Group | Posts | Model | Usual (median) | Recent average | Inside 80% range |",
             "|---|---|---|---|---|---|"]
    for name, part in [("All", test), ("Creators not used in training", unseen)]:
        lines.append(f"| {name} | {len(part):,} | {error(part, 'model'):.3f} | {error(part, 'usual_only'):.3f} | "
                     f"{error(part, 'average'):.3f} | {part.inside.mean():.1%} |" if len(part) else
                     f"| {name} | 0 | not tested | | | |")
    views = to_views(test.model, test.usual)
    lines += ["", f"Typical (median) miss in views: "
              f"{np.median(np.abs(views - test.actual) / np.maximum(test.actual, 1)):.0%}"]

    test["llm"] = np.nan
    if a.llm_posts > 0:
        groups = {u: g for u, g in df.groupby("user_id")}
        sample = test.sample(min(a.llm_posts, len(test)), random_state=0)
        failed = 0
        for i, r in tqdm(sample.iterrows(), total=len(sample), desc=f"Asking {a.llm_model}"):
            g = groups[r.user_id]
            try:
                guess = ask_llm(a, g[g.date < r.date].tail(10), r.date)
                if guess is not None:
                    test.loc[i, "llm"] = np.log((guess + 1) / (r.usual + 1))
            except (OSError, ValueError, KeyError, TypeError) as e:
                failed += 1
                if failed == 5 and test.llm.count() == 0:
                    print(f"\nStopping the language model test: {e}. Is Ollama running and the model pulled?")
                    break
        both = test.dropna(subset=["llm"])
        lines += ["", "## Language model baseline", ""]
        if len(both):
            lines += [f"Same {len(both)} posts for every method ({len(sample) - len(both)} without a usable "
                      "answer are left out).", "", "| Method | Error |", "|---|---|",
                      f"| Our model | {error(both, 'model'):.3f} |", f"| {a.llm_model} | {error(both, 'llm'):.3f} |",
                      f"| Usual (median) | {error(both, 'usual_only'):.3f} |",
                      f"| Recent average | {error(both, 'average'):.3f} |"]
        else:
            lines.append("NOT TESTED: the language model gave no usable answers.")

    test.assign(predicted_views=views, low_views=to_views(lo, test.usual), high_views=to_views(hi, test.usual))[
        ["post_id", "user_id", "date", "actual", "usual", "predicted_views", "low_views", "high_views",
         "inside"]].to_csv(OUT / "predictions.csv", index=False)
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\n\nSaved in {OUT}")


if __name__ == "__main__":
    main()
