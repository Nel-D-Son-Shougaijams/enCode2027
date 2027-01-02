"""Compare predictions with hand labels. Columns needed: post_id, relevant (0/1), avoid (0/1)."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from classifier import classify, post_similarities
from config import CLEAN, HERE, load_settings, log
from embeddings import Embedder
from prepare import load_clean


def post_metrics(labels, sim, threshold):
    """Return precision, recall, F1, average precision and predictions at a threshold."""
    pred = sim >= threshold
    pr, rc, f1, _ = precision_recall_fscore_support(labels, pred, average="binary", zero_division=0)
    ap = average_precision_score(labels, sim) if labels.any() else float("nan")
    return pr, rc, f1, ap, pred


def main():
    """Evaluate post-level classification and creator ranking against hand labels."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(CLEAN))
    p.add_argument("--brief", default=str(HERE / "data" / "example_brief.json"))
    p.add_argument("--labels", default=str(HERE / "data" / "labels.csv"))
    p.add_argument("--config")
    p.add_argument("--report", default=str(HERE.parent / "report" / "CONTENT_EVALUATION_REPORT.md"))
    p.add_argument("--make-template", type=int, metavar="N", help="write N random posts to label, then stop")
    a = p.parse_args()

    df = load_clean(a.data)
    if a.make_template:
        t = df[df.caption_clean != ""]
        t = t.sample(min(a.make_template, len(t)), random_state=0)[["post_id", "caption_clean"]]
        t.assign(relevant="", avoid="").to_csv(a.labels, index=False, encoding="utf-8-sig")
        log.info("Wrote %s. Fill relevant and avoid with 0 or 1 BEFORE looking at any scores.", a.labels)
        return
    header = pd.read_csv(a.labels, nrows=0).columns
    missing = [c for c in ("post_id", "relevant", "avoid") if c not in header]
    if missing:
        raise SystemExit(f"Labels file is missing columns {missing}. Found {list(header)}")
    labels = pd.read_csv(a.labels, usecols=["post_id", "relevant", "avoid"],
                         dtype={"post_id": str}).dropna(subset=["relevant", "avoid"])
    if labels.empty:
        raise SystemExit("No filled labels. Manual annotation is required.")
    s = load_settings(a.config)
    brief = json.loads(Path(a.brief).read_text(encoding="utf-8"))
    embedder = Embedder(s["model"])
    posts, _ = post_similarities(df, brief, embedder)
    j = posts.merge(labels[["post_id", "relevant", "avoid"]], on="post_id")
    if j.empty:
        raise SystemExit("No labelled post_id matches the data.")
    lines = ["# Content classification evaluation", "",
             f"Model `{s['model']}`; {len(j)} labelled posts.", "",
             "| Task | Positives | Precision | Recall | F1 | Average precision (ranking) |", "|---|---|---|---|---|---|"]
    errors = []
    for task, label, col, th in [("relevant", "relevant", "fit_sim", s["relevant_threshold"]),
                                 ("avoid", "avoid", "avoid_sim", s["avoid_threshold"])]:
        y = j[label].astype(int)
        pr, rc, f1, ap, pred = post_metrics(y, j[col], th)
        lines.append(f"| {task} | {y.sum()} | {pr:.2f} | {rc:.2f} | {f1:.2f} | {ap:.2f} |")
        for kind, mask in [("false positive", pred & (y == 0)), ("false negative", ~pred & (y == 1))]:
            errors += [f"- {task} {kind} ({r[col]:.2f}): {r.caption_clean[:120]}" for _, r in j[mask].iterrows()]
    # creator ranking: model score vs share of labelled posts marked relevant
    scored = classify(df, brief, embedder, s)
    model = pd.Series({r["user_id"]: r["content_fit_score"] for r in scored}, dtype=float)
    truth = j.groupby("user_id").relevant.apply(lambda x: x.astype(float).mean())
    both = pd.concat([model, truth], axis=1, keys=["model", "truth"]).dropna()
    rho = both.model.rank().corr(both.truth.rank()) if len(both) > 2 else float("nan")
    embedder.save()
    lines += ["", f"Creator ranking (Spearman, {len(both)} creators): {rho:.2f}", "",
              "Small samples are noisy. If you tune thresholds on these labels, test on a separate set.",
              "", "## Errors", ""] + (errors or ["None on this set."])
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote %s", a.report)


if __name__ == "__main__":
    main()
