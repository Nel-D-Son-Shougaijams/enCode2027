"""Step 1: load a CSV, find the columns, parse dates, clean.
   python prepare.py posts.csv [--output data/clean.csv] [--cutoff 2026-12-21]
       [--date COL] [--text COL]"""
import argparse, os, re, sys
import pandas as pd

ALIASES = {
    "post_id":    ["postid", "id", "tweetid"],
    "created_at": ["createdat", "date", "datetime", "timestamp", "createdutc", "postedat", "time"],
    "text":       ["text", "content", "body", "message", "caption", "tweet", "title"],
    "user_id":    ["userid", "creatorid", "authorid"],
}

def find_columns(df, chosen):
    """Map configured or aliased columns to canonical names, exiting if required ones are missing."""
    norm = {re.sub(r"[^a-z]", "", c.lower()): c for c in df.columns}
    found = {}
    for target, names in ALIASES.items():
        col = chosen.get(target) or next((norm[n] for n in names if n in norm), None)
        if col is not None and col not in df.columns:
            sys.exit(f"No column called '{col}'. Columns are: {list(df.columns)}")
        if col:
            found[target] = col
    for need in ("created_at", "text"):
        if need not in found:
            sys.exit(f"Can't find the {need} column. Columns are: {list(df.columns)}. Use --date / --text.")
    return found

def parse_dates(s):
    """ISO, DD/MM/YYYY HH:MM, or 10-digit Unix time. No timezone means UTC."""
    s = s.fillna("").str.strip()
    iso = pd.to_datetime(s.where(s.str.match(r"^\d{4}-")), format="ISO8601", utc=True, errors="coerce")
    dmy = pd.to_datetime(s, format="%d/%m/%Y %H:%M", utc=True, errors="coerce")
    unix = pd.to_datetime(pd.to_numeric(s.where(s.str.match(r"^\d{10}$"))), unit="s", utc=True, errors="coerce")
    return iso.fillna(dmy).fillna(unix)

def main():
    """Clean the input CSV, split accepted/rejected rows and write clean.csv plus rejected.csv."""
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--output", default="data/clean.csv", help="cleaned CSV output path")
    p.add_argument("--cutoff", help="ignore posts on or after this date (default: now)")
    p.add_argument("--date"); p.add_argument("--text")
    a = p.parse_args()

    header = list(pd.read_csv(a.input, nrows=0).columns)
    cols = find_columns(pd.DataFrame(columns=header), {"created_at": a.date, "text": a.text})
    raw = pd.read_csv(a.input, usecols=list(dict.fromkeys(cols.values())), dtype=str)
    df = pd.DataFrame({new: raw[old] for new, old in cols.items()})
    if "post_id" not in df:
        df["post_id"] = [str(i) for i in range(1, len(df) + 1)]

    df["date"] = parse_dates(df["created_at"])
    df["text"] = df["text"].fillna("").str.strip()
    cutoff = pd.Timestamp(a.cutoff, tz="UTC") if a.cutoff else pd.Timestamp.now(tz="UTC")

    df["reason"] = ""
    df.loc[df["text"] == "", "reason"] = "empty_text"
    df.loc[df["date"].isna(), "reason"] = "bad_date"
    df.loc[df["date"] >= cutoff, "reason"] = "after_cutoff"
    good = df["reason"] == ""
    repeat = df[good].duplicated("post_id")
    df.loc[repeat[repeat].index, "reason"] = "duplicate"

    output = os.path.abspath(a.output)
    rejected = os.path.join(os.path.dirname(output), "rejected.csv")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    clean = df[df["reason"] == ""].sort_values("date")
    output_columns = ["post_id", "date", "text"]
    if "user_id" in clean:
        output_columns.insert(1, "user_id")
    clean[output_columns].to_csv(output, index=False)
    df[df["reason"] != ""].to_csv(rejected, index=False)
    print(f"Columns used: {cols}")
    print(f"Loaded {len(df)}, kept {len(clean)}, rejected {len(df) - len(clean)}")
    print(clean[["post_id", "date", "text"]].head().to_string(index=False))

if __name__ == "__main__":
    main()
