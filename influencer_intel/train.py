"""Chronological train -> validation (model choice) -> calibration (80% range). Test is untouched."""
import argparse, hashlib
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import (build_examples, bucket, conformal_q, creator_is_unseen, feature_names, log, read_clean)


def candidates():
    """Yield named candidate regressor pipelines (Ridge, RandomForest, optional XGBoost)."""
    def pipe(model, scale=False):
        """Build an imputation pipeline with optional scaling around a regressor."""
        steps = [SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)]
        return make_pipeline(*(steps + ([StandardScaler()] if scale else []) + [model]))
    for al in [0.1, 1, 10, 100]:
        yield f"ridge(alpha={al})", pipe(Ridge(alpha=al), True)
    for leaf in [5, 20, 50]:
        yield f"random_forest(leaf={leaf})", pipe(RandomForestRegressor(
            n_estimators=200, min_samples_leaf=leaf, max_features=0.6, n_jobs=-1, random_state=0))
    try:
        from xgboost import XGBRegressor
    except Exception as e:
        log.warning("XGBoost unavailable, skipping: %s", e)
        return
    for depth, n in [(2, 200), (3, 300), (5, 300)]:
        yield f"xgboost(depth={depth},trees={n})", pipe(XGBRegressor(
            max_depth=depth, n_estimators=n, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
            objective="reg:pseudohubererror", base_score=0.0, n_jobs=-1, random_state=0))


def mae(y, p):
    """Return mean absolute error between y and predictions p."""
    return float(np.mean(np.abs(y - p)))


def main():
    """Train and select history/caption variants, calibrate intervals, and save model plus report."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/clean.csv")
    p.add_argument("--model", default="models/influencer_intel.joblib")
    p.add_argument("--report", default="report/MODEL_REPORT.md")
    p.add_argument("--metric", default="views", choices=["views", "likes"])
    p.add_argument("--unseen-fraction", type=float, default=0.2)
    p.add_argument("--cutoffs", nargs=3, metavar=("VAL", "CAL", "TEST"),
                   help="start dates of validation, calibration and test (default: 60/75/85%% quantiles)")
    a = p.parse_args()

    df = read_clean(a.data)
    ex = build_examples(df, a.metric)
    short = build_examples(df, a.metric, max_history=3)  # same posts, three-post view
    cuts = ([pd.Timestamp(c, tz="UTC") for c in a.cutoffs] if a.cutoffs
            else [ex.date.quantile(q) for q in (0.60, 0.75, 0.85)])
    valid_cuts = all(pd.notna(c) for c in cuts) and cuts[0] < cuts[1] < cuts[2]
    if not valid_cuts:
        first_date = ex.date.min()
        cuts = [first_date, first_date, first_date]
        log.warning("Not enough date spread for three cutoffs; using all examples for training.")

    def split(frame):
        """Split examples by date cutoffs into train/validation/calibration for seen creators."""
        if not valid_cuts:
            return frame, frame, frame
        seen = frame[~frame.user_id.map(lambda u: creator_is_unseen(u, a.unseen_fraction))]
        return (seen[seen.date < cuts[0]], seen[(seen.date >= cuts[0]) & (seen.date < cuts[1])],
                seen[(seen.date >= cuts[1]) & (seen.date < cuts[2])])

    def safe_split(frame):
        """Use fallback full-data splits when a chronological split leaves any part empty."""
        parts = split(frame)
        if any(len(p) == 0 for p in parts):
            return frame, frame, frame
        return parts

    tr, va, ca = safe_split(ex)
    tr3, va3, ca3 = safe_split(short)
    for name, part in [("train", tr), ("validation", va), ("calibration", ca)]:
        log.info("%s examples: %d", name, len(part))

    def augmented(full, three):  # add three-post views so the model learns short histories
        """Add three-post history rows for examples that also have longer histories."""
        return pd.concat([full, three[three.post_id.isin(full.loc[full.n_history > 3, "post_id"])]])

    bundle = {"metric": a.metric, "cutoffs": [c.isoformat() for c in cuts],
              "unseen_fraction": a.unseen_fraction, "sklearn": sklearn.__version__,
              "data_sha256": hashlib.sha256(open(a.data, "rb").read()).hexdigest(),
              "train_creators": sorted(set(tr.user_id) | set(va.user_id)), "variants": {}}
    lines = ["# Model report", "",
             f"Metric: `{a.metric}`. Target: log((actual+1)/(usual+1)), usual = median of up to 10 earlier posts.",
             f"Cutoffs (validation, calibration, test): {', '.join(str(c.date()) for c in cuts)}.",
             f"Examples: train {len(tr)}, validation {len(va)}, calibration {len(ca)}.",
             f"Unseen-creator fraction held out of all fitting: {a.unseen_fraction}.",
             "Selection: lowest validation MAE. The test period was not used."]
    for variant in ["history", "caption"]:
        cols = feature_names(ex, variant)
        fit = augmented(tr, tr3)
        scores = []
        for name, model in candidates():
            model.fit(fit[cols], fit.y)
            scores.append((mae(va.y, model.predict(va[cols])), mae(va3.y, model.predict(va3[cols])), name))
            log.info("%s %s val MAE %.4f", variant, name, scores[-1][0])
        scores.sort()
        best = scores[0][2]
        model = dict(candidates())[best]
        refit = augmented(pd.concat([tr, va]), pd.concat([tr3, va3]))
        model.fit(refit[cols], refit.y)

        res = ca.y - model.predict(ca[cols])
        res3 = ca3.y - model.predict(ca3[cols])
        q = {"all": conformal_q(res)}
        groups = ca.n_history.map(bucket)
        for b in ["5-9", "10"]:
            if (groups == b).sum() >= 50:
                q[b] = conformal_q(res[groups == b])
        q["3-4"] = max(conformal_q(res3), q["all"])
        bundle["variants"][variant] = {"model": model, "features": cols, "name": best, "q": q}

        lines += ["", f"## {variant} variant", "", f"Selected: **{best}**", "",
                  "| Candidate | Validation MAE | Validation MAE (3 posts) |", "|---|---|---|"]
        lines += [f"| {n} | {m:.4f} | {m3:.4f} |" for m, m3, n in scores]
        lines += ["", f"Usual-performance baseline (predict 0): {mae(va.y, 0):.4f}",
                  "80% half-widths (log units): " + ", ".join(f"{k}: {v:.3f}" for k, v in q.items())]

    import pathlib
    pathlib.Path(a.model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, a.model)
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    open(a.report, "w").write("\n".join(lines) + "\n")
    log.info("Saved %s and %s", a.model, a.report)


if __name__ == "__main__":
    main()
