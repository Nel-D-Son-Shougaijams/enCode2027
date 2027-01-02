"""Shared loading, history and feature logic. Training and inference both use this."""
import hashlib, logging, re
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("intel")

ENGAGEMENT = ["likes", "comments", "shares", "views"]
WINDOW = 10      # previous posts that define "usual"
MIN_HISTORY = 0  # allow training even for creators with no earlier posts
MODEL_COLUMNS = ["post_id", "user_id", "date", "views", "likes", "comments", "shares", "caption"]
EVAL_COLUMNS = MODEL_COLUMNS + ["followers"]


def parse_count(s: pd.Series) -> pd.Series:
    """'1,200' / '12K' / '3.4M' -> float. Invalid or negative -> NaN (never filled)."""
    def one(v):
        """Parse one engagement count string into a float or NaN."""
        if pd.isna(v):
            return np.nan
        m = re.fullmatch(r"([0-9]*\.?[0-9]+)([kmb]?)", str(v).strip().lower().replace(",", ""))
        if not m:
            return np.nan
        return float(m[1]) * {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}[m[2]]
    return s.map(one).astype(float)


def parse_dates(s: pd.Series, dayfirst=False) -> pd.Series:
    """Parse numeric Unix or mixed text dates into UTC timestamps."""
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9 and num.median() > 1e8:  # unix epoch, seconds or milliseconds
        out = pd.to_datetime(num, unit="ms" if num.median() > 1e11 else "s", utc=True, errors="coerce")
    else:
        out = pd.to_datetime(s.astype(str).where(s.notna()), format="mixed", dayfirst=dayfirst, utc=True, errors="coerce")
    return out


def read_clean(path, include_followers=False) -> pd.DataFrame:
    """Read only allowed model or evaluation columns after checking required headers."""
    allowed = EVAL_COLUMNS if include_followers else MODEL_COLUMNS
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in ("post_id", "user_id", "date") if c not in header]
    if missing:
        raise SystemExit(f"Missing required columns {missing}. Found {list(header)}")
    use = [c for c in allowed if c in header]
    df = pd.read_csv(path, usecols=use, dtype={"post_id": str, "user_id": str})
    df["date"] = pd.to_datetime(df["date"], utc=True, format="ISO8601")
    return df.sort_values(["user_id", "date", "post_id"]).reset_index(drop=True)


def creator_is_unseen(user_id: str, fraction: float) -> bool:
    """Stable hash split, independent of row order."""
    h = int(hashlib.sha256(f"intel:{user_id}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < fraction


def history_features(h: pd.DataFrame, when, metric: str) -> dict:
    """h: this creator's posts strictly before `when`, oldest first, at most WINDOW rows."""
    v = h[metric].to_numpy(float) if len(h) else np.array([], dtype=float)
    if len(v) == 0:
        f = {
            "n_history": 0,
            "log_usual": 0.0,
            "mean_vs_median": 0.0,
            "std_log": 0.0,
            "last1": 0.0,
            "last3": 0.0,
            "max_log": 0.0,
            "min_log": 0.0,
            "slope": 0.0,
            "days_since_last": np.nan,
            "posts_per_week": np.nan,
        }
        for col in ENGAGEMENT:
            if col != metric:
                f[f"{col}_rate"] = np.nan
        return f

    usual = float(np.median(v))
    lr = np.log((v + 1) / (usual + 1))
    dates = h["date"]
    span = max((dates.iloc[-1] - dates.iloc[0]).total_seconds() / 86400, 0.0)
    f = {
        "n_history": len(v),
        "log_usual": np.log1p(usual),
        "mean_vs_median": np.log((v.mean() + 1) / (usual + 1)),
        "std_log": lr.std() if len(v) > 1 else 0.0,
        "last1": lr[-1],
        "last3": np.median(lr[-3:]),
        "max_log": lr.max(),
        "min_log": lr.min(),
        "slope": np.polyfit(np.arange(len(v)), lr, 1)[0] if len(v) > 1 else 0.0,
        "days_since_last": (when - dates.iloc[-1]).total_seconds() / 86400,
        "posts_per_week": (len(v) - 1) / span * 7 if span > 0 else np.nan,
    }
    for col in ENGAGEMENT:
        if col == metric:
            continue
        if col in h:
            rate = h[col].to_numpy(float) / np.where(v > 0, v, np.nan)
            rate = rate[np.isfinite(rate)]
            f[f"{col}_rate"] = float(np.median(rate)) if len(rate) else np.nan
        else:
            f[f"{col}_rate"] = np.nan
    return f


def post_features(caption, when) -> dict:
    """Optional features of the planned post: only things knowable before publishing."""
    c = caption if isinstance(caption, str) else None
    return {
        "cap_len": np.nan if c is None else len(c),
        "cap_hashtags": np.nan if c is None else c.count("#"),
        "cap_mentions": np.nan if c is None else c.count("@"),
        "cap_question": np.nan if c is None else int("?" in c),
        "cap_ad": np.nan if c is None else int(bool(re.search(r"#ad\b|sponsor|paid partner|giveaway", c, re.I))),
        "hour_utc": when.hour,
        "weekday": when.dayofweek,
    }


def build_examples(df: pd.DataFrame, metric: str, max_history=WINDOW) -> pd.DataFrame:
    """One row per post with >= MIN_HISTORY strictly earlier posts (ties in time excluded)."""
    rows = []
    for uid, g in df.groupby("user_id", sort=True):
        g = g.sort_values(["date", "post_id"]).reset_index(drop=True)
        times = g["date"].astype("int64").to_numpy()
        for i in range(len(g)):
            r = g.iloc[i]
            if pd.isna(r[metric]):
                continue
            end = int(np.searchsorted(times, times[i], side="left"))
            if end < MIN_HISTORY:
                continue
            h = g.iloc[max(0, end - max_history):end]
            usual = float(np.median(h[metric])) if len(h) else float(r[metric])
            f = history_features(h, r["date"], metric)
            f.update(post_features(r.get("caption"), r["date"]))
            f.update(post_id=r["post_id"], user_id=uid, date=r["date"], actual=float(r[metric]),
                     usual=usual, mean_recent=float(h[metric].mean()) if len(h) else usual,
                     y=np.log((r[metric] + 1) / (usual + 1)))
            rows.append(f)
    if not rows:
        raise ValueError("No valid target metric values to train on.")
    return pd.DataFrame(rows).sort_values(["date", "post_id"]).reset_index(drop=True)


CAPTION_COLS = ["cap_len", "cap_hashtags", "cap_mentions", "cap_question", "cap_ad", "hour_utc", "weekday"]
META_COLS = ["post_id", "user_id", "date", "actual", "usual", "mean_recent", "y"]


def feature_names(ex: pd.DataFrame, variant: str) -> list:
    """Return feature columns for the history or caption variant."""
    base = [c for c in ex.columns if c not in META_COLS + CAPTION_COLS]
    return base + (CAPTION_COLS if variant == "caption" else [])


def bucket(n) -> str:
    """Map history length into a conformal interval bucket."""
    return "3-4" if n < 5 else "5-9" if n < 10 else "10"


def conformal_q(residuals, level=0.8) -> float:
    """Return the finite-sample conformal quantile of absolute residuals."""
    r = np.sort(np.abs(residuals))
    k = int(np.ceil((len(r) + 1) * level))
    return float(r[min(k, len(r)) - 1]) if len(r) else float("nan")


def interval(bundle_variant: dict, pred, n_history):
    """Return log-scale lower/upper prediction bounds from bucket-specific quantiles."""
    q = np.array([bundle_variant["q"].get(bucket(n), bundle_variant["q"]["all"]) for n in n_history])
    return pred - q, pred + q


def to_views(y, usual):
    """Convert log-ratio predictions back to non-negative view counts."""
    return np.maximum(np.exp(y) * (np.asarray(usual) + 1) - 1, 0)
