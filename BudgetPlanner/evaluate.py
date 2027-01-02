"""Replay the planner at past dates and score it on what was really published in the next 28 days.

For each date it rebuilds agent outputs from posts dated BEFORE that date (by running the two agents'
own scripts). Trend Scout files must be supplied per date in <trend-dir>/<date>/.

    python evaluate.py --posts posts.csv --creators creators.csv --brief brief.json \
        --dates 2026-05-01 2026-05-29 2026-06-26 2026-07-24 2026-08-21
"""
import argparse
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import most_followed
from config import load_config, log
from inputs import load_inputs
from optimizer import Infeasible
from planner import make_plan

HERE = Path(__file__).resolve().parent


def run(script, *args, cwd):
    """Run a Python script in the given working directory and raise if it fails."""
    r = subprocess.run([sys.executable, str(script), *map(str, args)], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{script.name} failed: {(r.stderr or r.stdout)[-600:]}")


def agent_outputs(posts, date, work, brief_path, a, models=None):
    """Run Intel and Auditor on posts. models=None trains them; otherwise reuse (altered-data test)."""
    work.mkdir(parents=True, exist_ok=True)
    work = work.resolve()
    posts.to_csv(work / "posts.csv", index=False)
    intel, aud = Path(a.intel_dir).resolve(), Path(a.auditor_dir).resolve()
    run(intel / "prepare.py", "--input", work / "posts.csv", "--output", work / "intel_clean.csv",
        "--report", work / "intel_data.md", cwd=work)
    im = models[0] if models else work / "intel.joblib"
    am = models[1] if models else work / "auditor.joblib"
    if not models:
        run(intel / "train.py", "--data", work / "intel_clean.csv", "--model", im,
            "--report", work / "intel_model.md", cwd=work)
    run(intel / "infer.py", "--history", work / "intel_clean.csv", "--model", im,
        "--as-of", date.date(), "--output", work / "intel.csv", cwd=work)
    pipe = [aud / "run_pipeline.py", "--input", work / "posts.csv", "--brief", brief_path,
            "--outdir", work / "audit", "--model", am]
    if not models:
        run(*pipe, cwd=work)  # cleans
        run(aud / "anomaly_detection" / "train.py", "--data", work / "audit" / "clean.csv", "--model", am,
            "--report", work / "audit_model.md", cwd=work)
    run(*pipe, cwd=work)
    return work / "intel.csv", work / "audit" / "all_creators.csv", (im, am)


def alter(posts, pool, seed, auditor_dir):
    """Alter 20% of the pool using Campaign Auditor's own manipulation functions."""
    folder = Path(auditor_dir).resolve() / "anomaly_detection"
    saved = sys.modules.pop("config")
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("manip", folder / "manipulations.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.path.remove(str(folder))
    sys.modules["config"] = saved
    rng = np.random.default_rng(seed)
    pool = sorted(pool)
    chosen = list(rng.choice(pool, int(round(0.2 * len(pool))), replace=False))
    groups = {u: g for u, g in posts.groupby("user_id")}
    altered = set()
    for n, u in enumerate(chosen):
        kind = ("spike", "history", "content")[n % 3]
        if kind == "spike":
            new = m.multiply(groups[u], rng)
        elif kind == "history":
            new = m.delete_third(groups[u], rng)
        else:
            donors = [d for d in pool if d != u and len(groups[d]) >= 5]
            new = m.replace_last(groups[u], groups[donors[rng.integers(len(donors))]], rng) if donors else None
        if new is not None:
            groups[u] = new
            altered.add(u)
    return pd.concat(groups.values(), ignore_index=True), altered


def history_stats(before):
    """Return {user_id: (median, p10, p90)} of up to the last 10 valid views per creator."""
    out = {}
    for u, g in before.groupby("user_id"):
        v = g.sort_values("date").views.dropna().tail(10)
        if len(v) >= 3:
            out[u] = (v.median(), v.quantile(0.1), v.quantile(0.9))
    return out


def realised(alloc, future, cfg, followers, altered=frozenset()):
    """n bought posts = the creator's first n posts in the window; unpublished or altered count zero."""
    total = spend = wasted = 0.0
    for u, n in alloc.items():
        price = [p for f, p in cfg["rate_card"] if followers[u] >= f][-1]
        spend += n * price
        if u in altered:
            wasted += n * price
            continue
        total += future[future.user_id == u].sort_values("date").views.head(n).fillna(0).sum()
    return {"views": float(total), "spend": spend, "spend_on_altered": wasted}


def plan_strategies(data, cfg, brief, date, followers, pool_rows):
    """Run the full planner, ablated agent variants and the most-followed baseline for one date."""
    variants = {"Full planner": {}, "Without Influencer Intel": {"intel": False},
                "Without Trend Scout": {"trend": False}, "Without Campaign Auditor": {"auditor": False},
                "Baseline: no AI agents": {"intel": False, "trend": False, "auditor": False}}
    out = {}
    for name, off in variants.items():
        c = copy.deepcopy(cfg)
        c["use"].update(off)
        try:
            out[name] = make_plan(data, c, brief, as_of=date)[3]
        except Infeasible as e:
            log.warning("%s on %s: %s", name, date.date(), e)
            out[name] = None
    out["Baseline: most followed"] = most_followed(pool_rows, cfg)
    return out


def main():
    """Replay the planner at each supplied date for normal and altered pools, then write results and report."""
    p = argparse.ArgumentParser()
    for name in ["posts", "creators", "brief"]:
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--dates", nargs="+", required=True)
    p.add_argument("--trend-dir", default="data/trends")
    p.add_argument("--intel-dir", default=str(HERE.parent / "influencer_intel"))
    p.add_argument("--auditor-dir", default=str(HERE.parent / "CampaignAuditor"))
    p.add_argument("--work", default="data/eval_work")
    p.add_argument("--report", default="report/EVALUATION_REPORT.md")
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args()

    brief_path = Path(a.brief).resolve()
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    cfg = load_config(brief=brief)
    posts_columns = ["post_id", "user_id", "date", "caption", "views", "likes", "comments", "shares"]
    header = pd.read_csv(a.posts, nrows=0).columns
    missing = [c for c in ("post_id", "user_id", "date", "views", "caption") if c not in header]
    if missing:
        raise SystemExit(f"Posts file is missing columns {missing}; found {list(header)}")
    posts = pd.read_csv(a.posts, usecols=[c for c in posts_columns if c in header],
                        dtype={"post_id": str, "user_id": str})
    posts["date"] = pd.to_datetime(posts.date, utc=True, format="mixed")
    posts["views"] = pd.to_numeric(posts.views, errors="coerce")
    posts = posts.drop_duplicates("post_id", keep="last")
    creator_header = pd.read_csv(a.creators, nrows=0).columns
    missing = [c for c in ("user_id", "followers") if c not in creator_header]
    if missing:
        raise SystemExit(f"Creators file is missing columns {missing}; found {list(creator_header)}")
    creators = pd.read_csv(a.creators, usecols=["user_id", "followers"], dtype={"user_id": str})
    results, notes = [], []
    for n, raw in enumerate(a.dates):
        date = pd.to_datetime(raw, utc=True)
        before = posts[posts.date < date]
        future = posts[(posts.date >= date) & (posts.date < date + pd.Timedelta(days=28))]
        if posts.date.max() < date + pd.Timedelta(days=28):
            notes.append(f"{raw}: data ends inside the 28-day window; unpublished zeros are overstated.")
        recent = before[before.date >= date - pd.Timedelta(days=28)].groupby("user_id").size()
        active = set(recent[recent >= 3].index) & set(creators.user_id)
        work = Path(a.work) / date.strftime("%Y-%m-%d")
        intel, audit, models = agent_outputs(before, date, work / "real", brief_path, a)
        tdir = Path(a.trend_dir) / date.strftime("%Y-%m-%d")
        trend = {k: str(tdir / f"{k}.csv") if (tdir / f"{k}.csv").exists() else None
                 for k in ["trends", "post_topics"]}
        if not all(trend.values()):
            notes.append(f"{raw}: Trend Scout NOT TESTED (no files in {tdir}).")

        def score(intel_file, audit_file, history, altered):
            """Evaluate every strategy on one scenario and append realised-view outcomes to results."""
            data = load_inputs(str(work / "creators.csv"), str(intel_file), str(audit_file), **trend)
            data["creators"] = data["creators"].copy()
            stats = history_stats(history)
            for i, col in enumerate(["usual", "usual_low", "usual_high"]):
                data["creators"][col] = data["creators"].user_id.map(lambda u: stats.get(u, (np.nan,) * 3)[i])
            # one common pool for every strategy: active, fit rule, priced, and has an estimate
            fit = data["auditor"].set_index("user_id").content_fit_score
            pool = [r for r in data["creators"].to_dict("records")
                    if r["followers"] == r["followers"] and fit.get(r["user_id"], -1) >= cfg["min_content_fit"]]
            data["creators"] = data["creators"][data["creators"].user_id.isin([r["user_id"] for r in pool])]
            followers = dict(zip(data["creators"].user_id, data["creators"].followers))
            plans = plan_strategies(data, cfg, brief, date, followers, pool)
            for name, alloc in plans.items():
                if alloc is None:
                    results.append({"date": raw, "test": "altered" if altered is not None else "normal",
                                    "strategy": name, "views": np.nan, "spend": np.nan, "spend_on_altered": np.nan})
                    continue
                r = realised(alloc, future, cfg, followers, altered or frozenset())
                results.append({"date": raw, "test": "altered" if altered is not None else "normal",
                                "strategy": name, **r})
            return pool

        work.mkdir(parents=True, exist_ok=True)
        creators[creators.user_id.isin(active)].to_csv(work / "creators.csv", index=False)
        pool = score(intel, audit, before, None)
        changed, altered = alter(before, [r["user_id"] for r in pool], a.seed + n, a.auditor_dir)
        i2, a2, _ = agent_outputs(changed, date, work / "altered", brief_path, a, models)
        score(i2, a2, changed, altered)
        notes.append(f"{raw}: pool {len(pool)} creators, {len(altered)} altered.")

    res = pd.DataFrame(results)
    res.to_csv(Path(a.work) / "results.csv", index=False)
    lines = ["# Evaluation report", "", f"Dates: {', '.join(a.dates)}. Seed {a.seed}. Results are real views "
             "published in the 28 days after each date. A strategy with no feasible plan on a date is left "
             "out of that date's mean, so check the `dates` column.", ""]
    if cfg["prices_simulated"]:
        lines += ["**Creator prices and spend figures are SIMULATED from a rate card.**", ""]
    for test, title in [("normal", "Normal data"), ("altered", "20% of pool altered (their spend earns zero)")]:
        g = res[res.test == test].groupby("strategy", sort=False).agg(
            dates=("views", "count"), views=("views", "mean"), spend=("spend", "mean"),
            altered_spend=("spend_on_altered", "mean"))
        full = g.views.get("Full planner", np.nan)
        lines += [f"## {title}", "", "| Strategy | Dates | Mean real views | Mean spend ₹ | Mean ₹ on altered "
                  "| Full planner minus this |", "|---|---|---|---|---|---|"]
        lines += [f"| {s} | {int(r.dates)} | {r.views:,.0f} | {r.spend:,.0f} | {r.altered_spend:,.0f} | "
                  f"{full - r.views:+,.0f} |" for s, r in g.iterrows()]
        if any("Trend Scout NOT TESTED" in x for x in notes):
            lines += ["", "Trend Scout was missing on at least one date, so the 'Without Trend Scout' comparison "
                      "is incomplete or NOT TESTED (a zero difference there means nothing)."]
        lines += [""]
    lines += ["## Notes", ""] + [f"- {x}" for x in notes] + [
        "- Five or fewer dates is a small sample. A negative difference means the full planner did worse.",
        "- Follower counts are assumed valid at each date; if recorded later, say so."]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote %s", a.report)


if __name__ == "__main__":
    main()
