"""Train all models from very large CSVs without filling the RAM. Run from the project folder.

    python train_large.py path/to/posts.csv            (or a folder of CSV files)
    python train_large.py data/ --map view_count=views creator_id=user_id

The files are read once, in chunks. Trend Scout uses weekly totals from ALL posts. The other models
cannot learn chunk by chunk, so they train on a sample of creators with their histories.
Content classification has no training step.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import psutil
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
TREND, INTEL = ROOT / "trend", ROOT / "influencer_intel"
AUDIT = ROOT / "CampaignAuditor" / "anomaly_detection"
WORK = ROOT / "outputs" / "training"
COLS = ["post_id", "user_id", "date", "caption", "views", "likes", "comments", "shares"]
NEEDED = ["post_id", "user_id", "date", "caption", "views"]
PER_CREATOR = 500      # newest posts kept per creator
GB = 1024 ** 3


class OutOfRoom(RuntimeError):
    """Raised when a training subprocess exceeds the memory budget."""
    pass


def parse_dates(s):
    """Parse ISO, DD/MM/YYYY and 10-digit Unix date strings to UTC timestamps."""
    s = s.fillna("").astype(str).str.strip()
    out = pd.to_datetime(s.where(s.str.match(r"^\d{4}-")), format="ISO8601", utc=True, errors="coerce")
    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y"):
        out = out.fillna(pd.to_datetime(s, format=fmt, utc=True, errors="coerce"))
    unix = pd.to_numeric(s.where(s.str.match(r"^\d{10}$")), errors="coerce")
    return out.fillna(pd.to_datetime(unix, unit="s", utc=True, errors="coerce"))


def chunks(files, mapping, size):
    """Yield chunks, with a progress bar based on how far into the files we are."""
    bar = tqdm(total=sum(f.stat().st_size for f in files), unit="B", unit_scale=True,
               unit_divisor=1024, desc="Reading data")
    rows = 0
    for f in files:
        header = pd.read_csv(f, nrows=0, encoding_errors="replace").columns
        names = {c: mapping.get(c.strip().lower(), c.strip().lower()) for c in header}
        missing = [c for c in NEEDED if c not in names.values()]
        if missing:
            raise SystemExit(f"{f.name} is missing {missing}. Its columns: {list(header)}. Use --map old=new")
        use = [c for c in header if names[c] in COLS]
        with open(f, "rb") as handle:
            done = 0
            for part in pd.read_csv(handle, usecols=use, dtype=str, chunksize=size, on_bad_lines="skip",
                                    encoding_errors="replace"):
                rows += len(part)
                bar.set_postfix_str(f"{rows:,} rows", refresh=False)
                bar.update(handle.tell() - done)
                done = handle.tell()
                yield part.rename(columns=names)
            bar.update(f.stat().st_size - done)
    bar.close()


def anonymise(df):
    """Replace IDs and handles before any model sees them. Same IDs as assistant/app.py uses.

    Only the required post columns are kept, so identity/extra columns such as username can never
    reach a training or inference step even if this helper is called directly.
    """
    df = df[[c for c in COLS if c in df.columns]].copy()
    alias = df.user_id.map(lambda u: "c_" + hashlib.sha256(u.encode()).hexdigest()[:8])
    captions = [re.sub(r"@[\w.]+", "@user", text) for text in df.caption]
    return df.assign(user_id=alias, caption=captions)


class Sample:
    """Uniform sample by hash. by='user_id' keeps whole creators; by='post_id' keeps single posts."""

    def __init__(self, by, cap):
        """Initialise an empty hash sample with its sampling rate and capacity."""
        self.by, self.cap, self.limit, self.parts, self.n = by, cap, 1.01, [], 0

    def add(self, df):
        """Add rows whose hash falls below the current sampling threshold, shrinking when over capacity."""
        h = pd.util.hash_pandas_object(df[self.by], index=False) / 2 ** 64
        keep = df[h < self.limit].assign(_h=h[h < self.limit])
        self.parts.append(keep)
        self.n += len(keep)
        if self.n > self.cap * 1.3:
            self.shrink()

    def shrink(self):
        """Deduplicate, cap per-creator rows and lower the hash threshold to fit capacity."""
        df = pd.concat(self.parts, ignore_index=True).drop_duplicates("post_id")
        if self.by == "user_id":
            df = df.sort_values("date").groupby("user_id").tail(PER_CREATOR)
        if len(df) > self.cap:
            df = df.sort_values("_h")
            self.limit = df._h.iloc[self.cap]
            df = df[df._h < self.limit]
        self.parts, self.n = [df], len(df)

    def save(self, path):
        """Write the anonymised sample to disk and return it."""
        self.shrink()
        out = anonymise(self.parts[0].drop(columns="_h"))
        out.to_csv(path, index=False)
        return out


def read_all(a, files):
    """Stream all input files once, collect weekly totals and save creator/topic samples."""
    creators = Sample("user_id", a.creator_rows)
    posts = Sample("post_id", a.topic_rows)
    weeks, total = Counter(), 0
    for df in chunks(files, a.mapping, a.chunk_rows):
        df = df.dropna(subset=["post_id", "user_id"])
        date = parse_dates(df.date)
        ok = date.notna() & (date < pd.Timestamp.now(tz="UTC"))
        df, date = df[ok].copy(), date[ok]
        df["date"] = date.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        df["caption"] = df.caption.fillna("").str.slice(0, 1000)
        day = date[df.caption.str.strip() != ""].dt.tz_localize(None).dt.normalize()
        weeks.update((day - pd.to_timedelta(day.dt.weekday, unit="D")).value_counts().to_dict())
        creators.add(df)
        posts.add(df[df.caption.str.strip() != ""])
        total += len(df)
    if not total:
        raise SystemExit("No usable posts found.")
    WORK.mkdir(parents=True, exist_ok=True)
    c = creators.save(WORK / "creator_sample.csv")
    t = posts.save(WORK / "topic_sample.csv")
    print(f"Creator sample: {len(c):,} posts from {c.user_id.nunique():,} creators. Topic sample: {len(t):,} posts.")
    return weeks, total, len(c), c.user_id.nunique(), len(t)


def run(folder, script, *args, limit):
    """Run one training script and stop it before the computer runs out of memory."""
    if not (folder / script).exists():
        raise RuntimeError(f"Missing file: {folder / script}")
    print(f"--- {folder.name}/{script}", flush=True)
    proc = subprocess.Popen([sys.executable, script, *map(str, args)], cwd=folder)
    parent = psutil.Process(proc.pid)
    try:
        while proc.poll() is None:
            used = 0
            try:
                for p in [parent, *parent.children(recursive=True)]:
                    used += p.memory_info().rss
            except psutil.NoSuchProcess:
                pass
            if used > limit or psutil.virtual_memory().available < 0.4 * GB:
                raise OutOfRoom(f"{script} reached {used / GB:.1f} GB; stopped to protect the computer")
            time.sleep(1)
    finally:
        if proc.poll() is None:
            try:
                for p in parent.children(recursive=True):
                    p.kill()
            except psutil.NoSuchProcess:
                pass
            proc.kill()
            proc.wait()
    if proc.returncode:
        raise RuntimeError(f"{script} failed (see the error above)")


def train_trend(a, weeks, limit):
    """Train Trend Scout on the post sample, scale counts using all-post totals, then train the forecaster."""
    sample = WORK / "topic_sample.csv"
    run(TREND, "prepare.py", sample, limit=limit)
    run(TREND, "topics.py", "--workers", 1, limit=limit)
    # turn sample counts into estimated counts for the whole data set
    labelled = pd.read_csv(TREND / "data" / "posts_with_topics.csv", usecols=["week_start", "topic"],
                           parse_dates=["week_start"])
    table = pd.read_csv(TREND / "data" / "weekly_topics.csv", index_col="week_start", parse_dates=True)
    share = pd.crosstab(labelled.week_start, labelled.topic, normalize="index")
    share = share.reindex(index=table.index, columns=table.columns, fill_value=0)
    totals = pd.Series([weeks.get(w, 0) for w in table.index], index=table.index)
    share.mul(totals, axis=0).round().astype(int).to_csv(TREND / "data" / "weekly_topics.csv")
    run(TREND, "train.py", "data/weekly_topics.csv", limit=limit)


def train_intel(limit):
    """Prepare and train Influencer Intel on the anonymised creator sample."""
    clean = WORK / "intel_clean.csv"
    model = INTEL / "models" / "influencer_intel.joblib"
    model.parent.mkdir(parents=True, exist_ok=True)
    run(INTEL, "prepare.py", "--input", WORK / "creator_sample.csv", "--output", clean,
        "--report", WORK / "intel_data_report.md", limit=limit)
    run(INTEL, "train.py", "--data", clean, "--model", model, "--report", WORK / "intel_model_report.md",
        limit=limit)


def train_auditor(limit):
    """Prepare and train Campaign Auditor anomaly model on the anonymised creator sample."""
    clean = WORK / "auditor_clean.csv"
    model = AUDIT / "models" / "auditor.joblib"
    model.parent.mkdir(parents=True, exist_ok=True)
    run(AUDIT, "prepare.py", "--input", WORK / "creator_sample.csv", "--output", clean,
        "--report", WORK / "auditor_data_report.md", limit=limit)
    run(AUDIT, "train.py", "--data", clean, "--model", model, "--report", WORK / "auditor_model_report.md",
        limit=limit)


def main():
    """Parse arguments, sample the data and train each requested pipeline with retries on memory pressure."""
    ram = psutil.virtual_memory()
    scale = ram.total / (8 * GB)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", help="CSV file or folder of CSV files")
    p.add_argument("--map", nargs="*", default=[], help="yourname=expectedname")
    p.add_argument("--max-ram-gb", type=float, default=min(ram.total * 0.65, ram.available * 0.85) / GB)
    p.add_argument("--chunk-rows", type=int, default=int(50_000 * scale))
    p.add_argument("--creator-rows", type=int, default=int(100_000 * scale))
    p.add_argument("--topic-rows", type=int, default=int(40_000 * scale))
    p.add_argument("--only", choices=["trend", "intel", "auditor"], nargs="*")
    a = p.parse_args()
    a.mapping = dict(m.lower().split("=", 1) for m in a.map)
    src = Path(a.data).resolve()
    files = sorted(src.glob("*.csv")) if src.is_dir() else [src]
    if not files or not all(f.is_file() for f in files):
        raise SystemExit(f"No CSV files found at {src}")
    limit = a.max_ram_gb * GB
    wanted = a.only or ["trend", "intel", "auditor"]
    print(f"RAM limit for training: {a.max_ram_gb:.1f} GB of {ram.total / GB:.0f} GB")

    weeks, total, c_rows, c_count, t_rows = read_all(a, files)
    results = {}
    for name in wanted:
        for attempt in range(3):
            try:
                if name == "trend":
                    train_trend(a, weeks, limit)
                elif name == "intel":
                    train_intel(limit)
                else:
                    train_auditor(limit)
                results[name] = "trained"
                break
            except OutOfRoom as e:
                if attempt == 2:
                    results[name] = f"FAILED: {e}"
                    break
                print(f"\n{e}. Retrying with half the sample.")
                a.creator_rows //= 2
                a.topic_rows //= 2
                weeks, total, c_rows, c_count, t_rows = read_all(a, files)
            except RuntimeError as e:
                results[name] = f"FAILED: {e}"
                break
    summary = {"posts_read": total, "creator_sample_posts": c_rows, "creator_sample_creators": int(c_count),
               "topic_sample_posts": t_rows, "results": results}
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if any(v != "trained" for v in results.values()):
        raise SystemExit("Some models did not train. Their old model files, if any, may be out of date.")


if __name__ == "__main__":
    main()