"""Clean a raw post CSV and write DATA_REPORT.md. Nothing is imputed here."""
import argparse
import pandas as pd
from common import ENGAGEMENT, MIN_HISTORY, WINDOW, log, parse_count, parse_dates

OUTPUT_COLUMNS = ["post_id", "user_id", "date", "views", "likes", "comments", "shares", "caption", "followers"]


def main():
    """Clean raw post CSV to allowed columns and write clean data plus report."""
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="data/clean.csv")
    p.add_argument("--report", default="report/DATA_REPORT.md")
    p.add_argument("--metric", default="views", choices=["views", "likes"])
    p.add_argument("--map", nargs="*", default=[], help="source=target, e.g. view_count=views")
    p.add_argument("--dayfirst", action="store_true", help="dates are DD/MM/YYYY")
    a = p.parse_args()

    raw_columns = list(pd.read_csv(a.input, nrows=0).columns)
    mapping = dict(m.lower().split("=", 1) for m in a.map)
    renamed = {c: mapping.get(c.strip().lower(), c.strip().lower()) for c in raw_columns}
    targets = set(renamed.values())
    missing = [c for c in ["post_id", "user_id", "date", a.metric] if c not in targets]
    if missing:
        raise SystemExit(f"Missing required columns {missing}. Found {raw_columns}. Use --map.")
    keep = [c for c in raw_columns if renamed[c] in OUTPUT_COLUMNS]
    df = pd.read_csv(a.input, usecols=keep, dtype=str)
    df.columns = [renamed[c] for c in df.columns]
    steps, notes, n0 = [], [], len(df)

    def drop(mask, why):
        """Drop masked rows and record why and how many were removed."""
        nonlocal df
        steps.append((why, int(mask.sum())))
        df = df[~mask]

    for c in ["post_id", "user_id"]:
        df[c] = df[c].str.strip()
        drop(df[c].isna() | (df[c] == ""), f"missing {c}")
    drop(df.duplicated(), "identical duplicate rows")
    conflicts = int(df.duplicated("post_id").sum())
    drop(df.duplicated("post_id", keep="last"), "repeated post_id (last row in file kept)")
    raw_date = df["date"]
    df["date"] = parse_dates(raw_date, a.dayfirst)
    drop(df["date"].isna(), "unparseable or missing date")
    drop(df["date"] > pd.Timestamp.now(tz="UTC"), "date in the future")

    for c in ENGAGEMENT + ["followers"]:
        if c in df:
            parsed = parse_count(df[c])
            notes.append(f"`{c}`: {int(df[c].isna().sum())} missing, "
                         f"{int((parsed.isna() & df[c].notna()).sum())} invalid (left blank)")
            df[c] = parsed
        else:
            notes.append(f"`{c}`: column absent")
    drop(df[a.metric].isna(), f"missing/invalid target metric `{a.metric}`")

    notes.append(f"zero `{a.metric}` rows kept: {int((df[a.metric] == 0).sum())}")
    if a.metric == "views" and "likes" in df:
        notes.append(f"rows with likes > views (kept, worth checking): {int((df.likes > df.views).sum())}")
    df = df[[c for c in OUTPUT_COLUMNS if c in df.columns]]
    notes.append("kept only required fields: " + ", ".join(df.columns))
    df = df.sort_values(["user_id", "date", "post_id"])
    counts = df.groupby("user_id").size()
    if df.empty:
        raise SystemExit("No valid rows remain.")

    import pathlib
    pathlib.Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.output, index=False, date_format="%Y-%m-%dT%H:%M:%S.%f%z")

    lines = ["# Data report", "", f"- Input rows: {n0}", f"- Clean rows: {len(df)}",
             f"- Creators: {len(counts)}",
             f"- Date range: {df.date.min().date()} to {df.date.max().date()}",
             f"- Conflicting/repeated post_id rows: {conflicts}",
             f"- Creators with <= {MIN_HISTORY} posts (no training example): {int((counts <= MIN_HISTORY).sum())}",
             f"- Creators with <= {WINDOW} posts (never a full window): {int((counts <= WINDOW).sum())}",
             "", "## Removed rows", "", "| Reason | Rows |", "|---|---|"]
    lines += [f"| {w} | {n} |" for w, n in steps]
    lines += ["", "## Quality notes", ""] + [f"- {n}" for n in notes]
    lines += ["", "## Limits to check by hand", "",
              "- Counts are snapshots taken when the data was collected, not at a fixed age. "
              "Recent posts may look weaker, and history counts may include later engagement.",
              "- Followers, if present, were probably recorded later. They are not model features.",
              "- Data source and licence: not recorded by this script; document them before sharing."]
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    open(a.report, "w").write("\n".join(lines) + "\n")
    log.info("Wrote %s (%d rows) and %s", a.output, len(df), a.report)


if __name__ == "__main__":
    main()
