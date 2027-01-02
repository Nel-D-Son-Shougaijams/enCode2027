"""Read and match the agents' files. Missing values stay missing."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def parse_count(value):
    """Accept numeric counts or strings such as '12K', '1.2M' or '28,488'."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip().lower().replace(",", "")
    match = re.fullmatch(r"(\d*\.?\d+)\s*([kmb]?)", text)
    if not match:
        return np.nan
    return float(match[1]) * {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}[match[2]]


def read(path, required, what, optional=()):
    """Read only required/optional columns after validating headers, IDs and uniqueness."""
    if not path or not Path(path).exists():
        raise ValueError(f"{what} file not found: {path}")
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(f"{what}: missing columns {missing}; found {list(header)}")
    allowed = list(dict.fromkeys([*required, *optional]))
    use = [c for c in allowed if c in header]
    dtype = {"user_id": str} if "user_id" in use else None
    df = pd.read_csv(path, usecols=use, dtype=dtype)
    if "user_id" in required:
        if df.user_id.isna().any():
            raise ValueError(f"{what}: blank user_id")
        if what != "post_topics" and df.user_id.duplicated().any():
            raise ValueError(f"{what}: duplicate user_id")
    return df


def load_inputs(creators, intel=None, auditor=None, trends=None, post_topics=None):
    """Load creators plus any available agent handoff tables into a dictionary."""
    creator_frame = read(creators, ["user_id", "followers"], "creators",
                         ["usual", "usual_low", "usual_high"])
    creator_frame = creator_frame.copy()
    creator_frame["followers"] = creator_frame["followers"].map(parse_count)
    data = {"creators": creator_frame}
    data["intel"] = read(intel, ["user_id", "usual_performance", "predicted_performance",
                                 "lower_estimate", "upper_estimate"], "Influencer Intel",
                         ["status"]) if intel else None
    data["auditor"] = read(auditor, ["user_id", "content_fit_score", "avoid_topic_risk_score",
                                     "anomaly_assessment"], "Campaign Auditor",
                           ["anomaly_evidence", "topic_distribution"]) if auditor else None
    data["trends"] = read(trends, ["topic", "predicted_growth"], "Trend Scout") if trends else None
    data["post_topics"] = (read(post_topics, ["user_id", "topic", "date"], "post_topics")
                           if post_topics else None)
    return data


def topic_distribution(value):
    """Parse the JSON topic distribution stored by Campaign Auditor."""
    try:
        return json.loads(value) if isinstance(value, str) else {}
    except json.JSONDecodeError:
        return {}
