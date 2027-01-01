"""Clean the post CSV. The original caption is preserved."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from config import CLEAN, log

REQUIRED = ["post_id", "user_id", "username", "date", "caption"]


def clean_text(t):
    """Only remove links and extra spaces. Hashtags, emoji, case and language are kept."""
    if not isinstance(t, str):
        return ""
    t = unicodedata.normalize("NFC", t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def prepare(df):
    df = df.rename(columns=str.lower).copy()
    if "username" not in df and "creator_name" in df:
        df["username"] = df["creator_name"]
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise SystemExit(f"Missing columns {missing}. Found {list(df.columns)}. Use --map.")
    report = {"input_rows": len(df)}
    for c in ["post_id", "user_id"]:
        df[c] = df[c].fillna("").str.strip()
    bad = (df.post_id == "") | (df.user_id == "")
    report["removed_missing_id"] = int(bad.sum())
    df = df[~bad]
    dup = df.duplicated("post_id", keep="last")
    report["removed_duplicate_post_id"] = int(dup.sum())
    df = df[~dup].copy()
    df["date"] = pd.to_datetime(df.date, format="mixed", utc=True, errors="coerce")
    bad = df.date.isna()
    report["removed_bad_date"] = int(bad.sum())
    df = df[~bad].copy()
    df["caption_clean"] = df.caption.map(clean_text)
    report.update(clean_rows=len(df), creators=int(df.user_id.nunique()),
                  empty_captions_kept=int((df.caption_clean == "").sum()))
    return df.sort_values(["user_id", "date", "post_id"]), report


def load_clean(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["date"] = pd.to_datetime(df.date, utc=True, format="ISO8601")
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=str(CLEAN))
    p.add_argument("--map", nargs="*", default=[], help="source=target")
    a = p.parse_args()
    df = pd.read_csv(a.input, dtype=str)
    df = df.rename(columns=dict(m.split("=", 1) for m in a.map))
    df, report = prepare(df)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, date_format="%Y-%m-%dT%H:%M:%S.%f%z")
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    log.info("%s", report)


if __name__ == "__main__":
    main()
