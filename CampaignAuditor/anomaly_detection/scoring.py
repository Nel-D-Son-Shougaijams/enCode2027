"""Turn raw detector outputs into comparable scores and an assessment."""
import numpy as np
import pandas as pd

from config import FLAG_PCT
from features import check_creator, creator_features

NAMES = {"spike": "performance_anomaly_score", "history": "history_integrity_score",
         "content": "content_consistency_score"}


def raw_scores(df, embed):
    """Return raw detector checks and Isolation Forest features keyed by creator."""
    checks, feats = {}, {}
    for uid, g in df.groupby("user_id"):
        checks[uid], feats[uid] = check_creator(g, embed), creator_features(g)
    return checks, pd.DataFrame.from_dict(feats, orient="index")


def percentile(ref, x):
    """Return the empirical percentile of x within sorted reference values."""
    return float(np.searchsorted(ref, x, side="left") / len(ref)) if len(ref) else np.nan


def score(df, bundle, embed):
    """Score creators against reference distributions and assign a review assessment."""
    checks, feats = raw_scores(df, embed)
    forest = -bundle["forest"].score_samples(feats[bundle["columns"]])
    rows = []
    for uid, anomaly in zip(feats.index, forest):
        row = {"user_id": uid, "n_posts": int(feats.n_posts[uid]),
               "anomaly_score": percentile(bundle["refs"]["forest"], anomaly)}
        flags, evidence, pcts, tail = [], [], [], 0.0
        for key, column in NAMES.items():
            raw, ev = checks[uid][key]
            ref = bundle["refs"][key]
            row[column] = np.nan
            if np.isnan(raw) or not len(ref):
                flags.append(f"{key}:not_assessed")
                continue
            row[column] = p = percentile(ref, raw)
            pcts.append(p)
            tail = max(tail, raw / (np.quantile(ref, 0.95) + 1e-9))
            if p >= FLAG_PCT and raw > 0:
                flags.append(key)
                evidence.append(f"[{key}] {ev}")
        hits = sum(f in NAMES for f in flags)
        iso = row["anomaly_score"]
        if iso >= FLAG_PCT:
            flags.append("overall_pattern")
            evidence.append("[isolation forest] Combined posting and engagement profile is unusual "
                            "compared with training creators. It does not say which feature caused this.")
        suspicion = 0.85 * max(pcts) + 0.15 * iso if pcts else 0.15 * iso
        row["rank_score"] = suspicion + 0.001 * min(tail, 20)  # breaks ties at the top
        assessment = ("Highly suspicious" if hits >= 2 else
                      "Needs review" if hits or iso >= FLAG_PCT else
                      "Normal" if pcts else "Not enough data")
        row.update(flags="; ".join(flags), evidence=" | ".join(evidence), overall_assessment=assessment)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("rank_score", ascending=False).reset_index(drop=True)
