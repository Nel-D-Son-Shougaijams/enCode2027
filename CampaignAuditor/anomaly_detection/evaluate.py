"""Competition procedure: 20 draws of 50 held-out creators, 10 altered, flag the 10 least trusted."""
import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np

from config import CLEAN, EVAL_REPORT, MODEL, log
from features import make_embedder
from manipulations import KINDS, draw
from prepare import load_clean
from scoring import score


def baseline(df):
    """Largest jump: two consecutive posts, each / creator's usual (median) views; take the lower."""
    jumps = {}
    for u, g in df.groupby("user_id"):
        v = g.sort_values("date").views.to_numpy(float)
        r = v / max(np.nanmedian(v), 1) if np.isfinite(v).any() else v
        pairs = np.minimum(r[:-1], r[1:])
        pairs = pairs[np.isfinite(pairs)]
        jumps[u] = pairs.max() if len(pairs) else 0
    return sorted(jumps, key=jumps.get, reverse=True)[:10]


def main():
    """Run repeated sampled-alteration trials and write the evaluation report."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(CLEAN))
    p.add_argument("--model", default=str(MODEL))
    p.add_argument("--report", default=str(EVAL_REPORT))
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args()

    b = joblib.load(a.model)
    if hashlib.sha256(Path(a.data).read_bytes()).hexdigest() != b["data_sha256"]:
        raise SystemExit("Data differs from training; run train.py again first.")
    df = load_clean(a.data)
    embed = make_embedder(b["embedder"])
    rng = np.random.default_rng(a.seed)
    names = ["Our system (combined)", "Three checks only", "Isolation Forest only", "Baseline: sudden jump"]
    caught = {n: {k: [0, 0] for k in KINDS} for n in names}
    totals = {n: [] for n in names}
    any_flag, clean = 0, 0
    for _ in range(a.draws):
        data, truth = draw(df, b["test"], embed, rng)
        if data.empty:
            continue
        out = score(data, b, embed)
        checks = out[["performance_anomaly_score", "history_integrity_score",
                      "content_consistency_score"]].max(axis=1).fillna(0)
        order = rng.permutation(len(out))  # random tie-breaking
        top = lambda s: list(out.user_id.to_numpy()[order][np.argsort(-s.to_numpy()[order], kind="stable")][:10])
        picks = {names[0]: list(out.user_id[:10]), names[1]: top(checks),
                 names[2]: top(out.anomaly_score), names[3]: baseline(data)}
        for n, chosen in picks.items():
            totals[n].append(sum(u in truth for u in chosen))
            for u, kind in truth.items():
                caught[n][kind][0] += u in chosen
                caught[n][kind][1] += 1
        untouched = out[~out.user_id.isin(truth)]
        any_flag += (untouched.overall_assessment.isin(["Needs review", "Highly suspicious"])).sum()
        clean += len(untouched)
    embed.save()

    marker = Path(a.model).with_suffix(".test_runs")
    runs = int(marker.read_text()) + 1 if marker.exists() else 1
    marker.write_text(str(runs))
    size = max(1, min(50, len(b["test"])))
    lines = ["# Evaluation report", "",
             f"{a.draws} draws of {size} creators from {len(b['test'])} held-out creators, seed {a.seed}, "
             f"caption encoder `{b['embedder']}`. Times this model was evaluated: {runs}."]
    if size < 50 or a.draws != 20:
        lines += ["", "**NOT the official protocol** (fewer than 50 creators per draw, or not 20 draws)."]
    lines += ["", "Draws overlap because they share one test pool. Alterations are our own reading of the rules.",
              "", "| Method | Caught of 10 (mean) | min-max | " + " | ".join(f"{k} rate" for k in KINDS) + " | "
              "Unaltered in top 10 |", "|---|---|---|---|---|---|---|"]
    for n in names:
        vals = totals[n] if totals[n] else [0]
        rates = " | ".join(f"{c / t:.0%}" if t else "n/a" for c, t in caught[n].values())
        lines.append(f"| {n} | {np.mean(vals):.2f} | {min(vals)}-{max(vals)} | {rates} | "
                     f"{10 - np.mean(vals):.2f} |")
    lines += ["", f"Random guessing would catch about {100 / size:.1f} of 10.",
              f"Unaltered creators marked for review by our system: {(any_flag / clean) if clean else 0:.1%}."]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote %s", a.report)


if __name__ == "__main__":
    main()
