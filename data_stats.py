"""Posts per creator and the time range of their posts. Reads only; handles large CSVs.

    python data_stats.py posts.csv
    python data_stats.py posts.csv --map creator_id=user_id created_at=date
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def parse_dates(s):
    """Parse ISO, DD/MM/YYYY and 10-digit Unix date strings to UTC timestamps."""
    s = s.fillna("").str.strip()
    out = pd.to_datetime(s.where(s.str.match(r"^\d{4}-")), format="ISO8601", utc=True, errors="coerce")
    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y"):
        out = out.fillna(pd.to_datetime(s, format=fmt, utc=True, errors="coerce"))
    unix = pd.to_numeric(s.where(s.str.match(r"^\d{10}$")), errors="coerce")
    return out.fillna(pd.to_datetime(unix, unit="s", utc=True, errors="coerce"))


def main():
    """Stream a CSV, summarise posts and date range per creator, and write the table."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--map", nargs="*", default=[], help="yourname=expectedname")
    p.add_argument("--output", default="creator_stats.csv")
    p.add_argument("--hide-names", action="store_true", help="show codes instead of creator IDs")
    a = p.parse_args()
    source = Path(a.csv).resolve()
    if Path(a.output).resolve() == source:
        raise SystemExit("--output must not be your data file.")
    mapping = dict(m.lower().split("=", 1) for m in a.map)
    header = pd.read_csv(source, nrows=0, encoding_errors="replace").columns
    names = {c: mapping.get(c.strip().lower(), c.strip().lower()) for c in header}
    missing = [c for c in ("user_id", "date") if c not in names.values()]
    if missing:
        raise SystemExit(f"Missing columns {missing}. The file has: {list(header)}. Use --map old=new")
    use = [c for c in header if names[c] in ("user_id", "date", "post_id")]

    parts, rows, no_user = [], 0, 0
    bar = tqdm(total=source.stat().st_size, unit="B", unit_scale=True, unit_divisor=1024, desc="Reading")
    with open(source, "rb") as handle:
        done = 0
        for chunk in pd.read_csv(handle, usecols=use, dtype=str, chunksize=100_000,
                                 on_bad_lines="skip", encoding_errors="replace"):
            chunk = chunk.rename(columns=names)
            rows += len(chunk)
            no_user += int(chunk.user_id.isna().sum())
            chunk = chunk.dropna(subset=["user_id"])
            chunk["when"] = parse_dates(chunk.date)
            parts.append(chunk.groupby("user_id").agg(posts=("user_id", "size"), dated=("when", "count"),
                                                      first=("when", "min"), last=("when", "max")))
            if len(parts) > 20:      # merge often so memory stays small
                parts = [merge(parts)]
            bar.update(handle.tell() - done)
            done = handle.tell()
    bar.close()
    if not parts or not sum(len(x) for x in parts):
        raise SystemExit("No posts with a creator ID were found.")

    t = merge(parts).sort_values("posts", ascending=False)
    t["days"] = (t["last"] - t["first"]).dt.days
    t["posts_per_week"] = (t.dated / (t.days / 7).where(t.days >= 7)).round(2)
    t["bad_dates"] = t.posts - t.dated
    if a.hide_names:
        t.index = ["c_" + hashlib.sha256(u.encode()).hexdigest()[:8] for u in t.index]
    table = t.drop(columns="dated").rename_axis("user_id")
    for col in ("first", "last"):
        table[col] = table[col].dt.strftime("%Y-%m-%d")
    table.to_csv(a.output)

    print(f"\nRows read: {rows:,}   (rows without a creator ID: {no_user:,})")
    print(f"Creators: {len(t):,}")
    print(f"Date range: {t['first'].min():%Y-%m-%d} to {t['last'].max():%Y-%m-%d}")
    print(f"Posts per creator: lowest {t.posts.min():,}, middle {t.posts.median():,.0f}, highest {t.posts.max():,}")
    print(f"Creators with 40+ posts: {(t.posts >= 40).sum():,}")
    print(f"Creators with 12+ months of history: {(t.days >= 365).sum():,}")
    print(f"Creators with both: {((t.posts >= 40) & (t.days >= 365)).sum():,}")
    print(f"Unreadable or missing dates: {t.bad_dates.sum():,}")
    print("Note: duplicate posts are counted each time they appear.")
    print("\nTop 20 creators by posts:")
    print(table.head(20).to_string())
    print(f"\nFull table saved to {a.output}")


def merge(parts):
    """Merge partial creator summary tables by summing counts and combining dates."""
    return pd.concat(parts).groupby(level=0).agg({"posts": "sum", "dated": "sum", "first": "min", "last": "max"})


if __name__ == "__main__":
    main()
