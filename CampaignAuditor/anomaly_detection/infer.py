"""Audit every creator in a cleaned CSV. Call audit() from a main application."""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from config import CLEAN, MODEL, OUTPUT, log
from features import make_embedder
from prepare import load_clean
from scoring import score


def audit(df, model_path=MODEL, as_of=None):
    """Audit creators with a trained bundle; optionally ignore posts after as_of."""
    bundle = joblib.load(model_path)  # only load model files you created
    if as_of:
        df = df[df.date <= pd.to_datetime(as_of, utc=True)]
    embed = make_embedder(bundle["embedder"])  # must match training
    result = score(df, bundle, embed)
    embed.save()
    return result


def main():
    """Load clean data and a model, audit every creator and write the CSV handoff."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(CLEAN))
    p.add_argument("--model", default=str(MODEL))
    p.add_argument("--output", default=str(OUTPUT))
    p.add_argument("--as-of", help="ignore posts after this date")
    p.add_argument("--hide-names", action="store_true")
    a = p.parse_args()
    out = audit(load_clean(a.data), a.model, a.as_of)
    if a.hide_names:
        alias = {u: f"creator_{i:03d}" for i, u in enumerate(sorted(out.user_id), 1)}
        out["user_id"] = out.user_id.map(alias)
        log.warning("Caption words in evidence may still identify creators; read before submitting.")
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out.drop(columns="rank_score").to_csv(a.output, index=False, float_format="%.3f")
    log.info("Audited %d creators -> %s", len(out), a.output)


if __name__ == "__main__":
    main()
