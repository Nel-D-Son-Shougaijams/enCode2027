"""Fit Isolation Forest on training creators; choose settings on separate development creators."""
import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from config import CLEAN, MODEL, MODEL_REPORT, SEED, SPLIT, log
from features import make_embedder
from manipulations import draw
from prepare import load_clean
from scoring import raw_scores

DOC = """## How it works

All detectors look back over the whole supplied history (an audit, not a forecast).

- **Isolation Forest:** random splits isolate unusual creator profiles quickly. Fitted on training creators only.
- **Spikes/drops:** a run of 2+ posts within 14 days where every post is far from the creator's other posts.
- **Missing history:** longest gap compared with the creator's other gaps.
- **Content:** similarity of the last 5 captions to earlier ones, compared with earlier 5-post blocks.

Scores are percentiles against reference creators (0 to 1, higher = more unusual). They are NOT
fraud probabilities. "Reference" creators are assumed mostly genuine, which has not been verified.
"""


def split_creators(users):
    """Deterministically split creators into train/development/test with small-data fallbacks."""
    order = sorted(users, key=lambda u: hashlib.sha256(f"{SEED}:{u}".encode()).hexdigest())
    n = len(order)
    if n == 0:
        return [], [], []
    if n == 1:
        return order, order, order
    if n == 2:
        return order[:1], order[1:], order[1:]
    a = max(1, int(n * SPLIT[0]))
    b = a + max(1, int(n * SPLIT[1]))
    if b >= n:
        b = n - 1
    if b <= a:
        a = max(1, n - 2)
        b = n - 1
    return order[:a], order[a:b], order[b:]


def main():
    """Fit candidate Isolation Forests, choose on development AUC, and save model plus report."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(CLEAN))
    p.add_argument("--model", default=str(MODEL))
    p.add_argument("--report", default=str(MODEL_REPORT))
    p.add_argument("--embedder", default="auto", choices=["auto", "st", "hashing"])
    a = p.parse_args()

    df = load_clean(a.data)
    train, dev, test = split_creators(df.user_id.unique())
    embed = make_embedder(a.embedder)
    ref_checks, ref_feats = raw_scores(df[df.user_id.isin(train + dev)], embed)
    X = ref_feats.loc[train]
    columns = list(X.columns)
    # IsolationForest needs at least two rows for the small sampling settings.
    X_fit = X if len(X) >= 2 else pd.concat([X, X], ignore_index=True)

    # development draws: altered copies of dev creators only
    draws = []
    rng = np.random.default_rng(SEED)
    if len(dev):
        for _ in range(5):
            try:
                data, truth = draw(df, dev, embed, rng)
                if data.empty:
                    continue
                _, feats = raw_scores(data, embed)
                if columns and all(c in feats for c in columns):
                    draws.append((feats[columns], feats.index.isin(truth)))
            except Exception as exc:
                log.warning("Skipping development draw: %s", exc)
    results = []
    for n in [100, 300]:
        for samples in [0.5, 1.0]:
            for max_f in [0.5, 1.0]:
                model = make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                    IsolationForest(n_estimators=n, max_samples=samples, max_features=max_f,
                                    contamination=0.05, random_state=SEED))
                model.fit(X_fit)
                aucs = [roc_auc_score(y, -model.score_samples(f)) for f, y in draws if 0 < y.sum() < len(y)]
                auc = float(np.mean(aucs)) if aucs else float("nan")
                results.append((auc, n, samples, max_f, model))
    best = max(results, key=lambda r: -1 if np.isnan(r[0]) else r[0])
    forest = best[4]

    refs = {"forest": np.sort(-forest.score_samples(ref_feats.loc[dev, columns])) if len(dev) else np.array([])}
    for key in ["spike", "history", "content"]:
        v = np.array([c[key][0] for c in ref_checks.values()])
        refs[key] = np.sort(v[~np.isnan(v)])
    Path(a.model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"forest": forest, "columns": columns, "refs": refs, "test": test,
                 "embedder": embed.backend,
                 "data_sha256": hashlib.sha256(Path(a.data).read_bytes()).hexdigest()}, a.model)
    embed.save()

    lines = ["# Model report", "", DOC,
             f"Creators: train {len(train)}, development {len(dev)}, final test {len(test)}. "
             f"Caption encoder: {embed.backend}.", "", "## Isolation Forest settings (development AUC)", "",
             "| Trees | max_samples | max_features | AUC |", "|---|---|---|---|"]
    lines += [f"| {n} | {s} | {f} | {auc:.3f} |" for auc, n, s, f, _ in results]
    lines += ["", f"Chosen: trees={best[1]}, max_samples={best[2]}, max_features={best[3]}.",
              "`contamination` is fixed at 0.05: it only moves sklearn's yes/no threshold and does not change "
              "the scores or ranking, so tuning it here would have no effect."]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Saved %s", a.model)


if __name__ == "__main__":
    main()
