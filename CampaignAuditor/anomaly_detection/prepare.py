"""Clean the raw CSV. Posts with missing metrics are KEPT so no false history gaps are created."""
import argparse
import re

import numpy as np
import pandas as pd

from config import CLEAN, DATA_REPORT, METRICS, MIN_POSTS, log

CLEAN_COLUMNS = ["post_id", "user_id", "date", "views", "likes", "comments", "shares", "caption"]


def parse_count(v):
    """Parse counts like '1,200', '12K' or '3.4M' into floats; invalid becomes NaN."""
    m = re.fullmatch(r"(\d*\.?\d+)([kmb]?)", str(v).strip().lower().replace(",", ""))
    return float(m[1]) * {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}[m[2]] if m else np.nan


def main():
    """Clean raw input to allowed columns, write the clean CSV and a data report."""
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="posts.csv")
    p.add_argument("--output", default=str(CLEAN))
    p.add_argument("--report", default=str(DATA_REPORT))
    p.add_argument("--map", nargs="*", default=[], help="source=target, e.g. view_count=views")
    p.add_argument("--dayfirst", action="store_true")
    a = p.parse_args()

    raw_columns = list(pd.read_csv(a.input, nrows=0).columns)
    mapping = dict(m.lower().split("=", 1) for m in a.map)
    renamed = {c: mapping.get(c.strip().lower(), c.strip().lower()) for c in raw_columns}
    targets = set(renamed.values())
    missing = [c for c in ["post_id", "user_id", "date", "views"] if c not in targets]
    if missing:
        raise SystemExit(f"Missing columns {missing}. Found {raw_columns}. Use --map.")
    allowed = set(CLEAN_COLUMNS) | set(METRICS)
    keep = [c for c in raw_columns if renamed[c] in allowed]
    df = pd.read_csv(a.input, usecols=keep, dtype=str)
    df.columns = [renamed[c] for c in df.columns]
    n0, removed = len(df), []

    def drop(mask, why):
        """Drop masked rows from df and record the reason and count."""
        nonlocal df
        removed.append((why, int(mask.sum())))
        df = df[~mask].copy()

    for c in ["post_id", "user_id"]:
        drop(df[c].isna() | (df[c].str.strip() == ""), f"missing {c}")
    drop(df.duplicated("post_id", keep="last"), "duplicate post_id (last kept)")
    num = pd.to_numeric(df.date, errors="coerce")
    if len(df) and num.notna().mean() > 0.9 and num.median() > 1e8:
        df["date"] = pd.to_datetime(num, unit="ms" if num.median() > 1e11 else "s", utc=True, errors="coerce")
    else:
        df["date"] = pd.to_datetime(df.date, format="mixed", dayfirst=a.dayfirst, utc=True, errors="coerce")
    drop(df.date.isna(), "missing or unreadable date")
    drop(df.date > pd.Timestamp.now(tz="UTC"), "future date")
    notes = []
    for c in METRICS:
        if c not in df:
            notes.append(f"`{c}` column absent")
            continue
        df[c] = df[c].map(parse_count, na_action="ignore").astype(float)
        notes.append(f"`{c}`: {int(df[c].isna().sum())} missing or invalid (left blank, post kept)")
    if "caption" in df:
        notes.append(f"captions blank: {int(df.caption.fillna('').str.strip().eq('').sum())}")
    else:
        notes.append("`caption` column absent")
    if df.empty:
        raise SystemExit("No valid rows.")
    df = df[[c for c in CLEAN_COLUMNS if c in df.columns]]
    notes.append("kept only required fields: " + ", ".join(df.columns))
    df = df.sort_values(["user_id", "date", "post_id"])
    counts = df.groupby("user_id").size()

    from pathlib import Path
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.output, index=False, date_format="%Y-%m-%dT%H:%M:%S.%f%z")
    lines = ["# Data report", "", f"- Input rows: {n0}", f"- Clean rows: {len(df)}",
             f"- Creators: {len(counts)}", f"- Creators under {MIN_POSTS} posts: {int((counts < MIN_POSTS).sum())}",
             f"- Dates: {df.date.min().date()} to {df.date.max().date()}", "",
             "## Removed", ""] + [f"- {w}: {n}" for w, n in removed] + ["", "## Quality", ""]
    lines += [f"- {n}" for n in notes] + ["", "## Limitations", "",
        "- Source and licence: not recorded by this script; document them before sharing.",
        "- Creators are not verified as genuine; existing anomalies may be in the data.",
        "- If the collector returned only recent posts or skipped some, gaps may be collection artefacts.",
        "- Counts are snapshots; recent posts have had less time to gather views."]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Saved %s (%d rows)", a.output, len(df))


def load_clean(path):
    """Read a clean CSV using only required columns and parse dates."""
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in ("post_id", "user_id", "date", "views") if c not in header]
    if missing:
        raise SystemExit(f"Missing required columns {missing}. Found {list(header)}")
    use = [c for c in CLEAN_COLUMNS if c in header]
    dtype = {c: str for c in ("post_id", "user_id", "caption") if c in use}
    df = pd.read_csv(path, usecols=use, dtype=dtype)
    df["date"] = pd.to_datetime(df.date, utc=True, format="ISO8601")
    return df


if __name__ == "__main__":
    main()
