"""Step 2: embed posts in parallel chunks, cluster with BERTopic, count topics per week.
   python topics.py [--input data/clean.csv] [--output-dir data]
       [--topics 6] [--min-size 15] [--workers 2]"""
import argparse, logging, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

MODEL, CHUNK = "all-MiniLM-L6-v2", 512
log = logging.getLogger("topics")
_model = None

def start_worker(threads):
    """Initialise a worker process with a Sentence Transformers model and limited CPU threads."""
    global _model
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(threads)          # stop workers fighting over the same CPU cores
    _model = SentenceTransformer(MODEL)

def encode(chunk):
    """Encode one text chunk with the worker's global model."""
    return _model.encode(chunk, show_progress_bar=False)

def embed(texts, workers):
    """Embed unique texts in parallel chunks and restore the original row order."""
    unique = list(dict.fromkeys(texts))     # repeated posts are only processed once
    chunks = [unique[i:i + CHUNK] for i in range(0, len(unique), CHUNK)]
    workers = max(1, min(workers, len(chunks)))
    log.info("Embedding %d unique posts: %d chunks, %d at a time", len(unique), len(chunks), workers)
    threads = max(1, (os.cpu_count() or 2) // workers)
    done = [None] * len(chunks)
    with ProcessPoolExecutor(workers, initializer=start_worker, initargs=(threads,)) as pool:
        jobs = {pool.submit(encode, c): i for i, c in enumerate(chunks)}
        with tqdm(total=len(unique), unit="post", desc="Embedding") as bar:
            for job in as_completed(jobs):
                i = jobs[job]
                done[i] = job.result()
                bar.update(len(chunks[i]))
    where = {t: i for i, t in enumerate(unique)}
    return np.vstack(done)[[where[t] for t in texts]]

def main():
    """Read cleaned posts, fit/label BERTopic, build weekly counts and write outputs/plots."""
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/clean.csv", help="cleaned posts CSV")
    p.add_argument("--output-dir", help="where to write posts_with_topics.csv and weekly_topics.csv "
                                         "(default: the input file's folder)")
    p.add_argument("--topics", type=int, help="merge down to about this many topics")
    p.add_argument("--min-size", type=int, default=15)
    p.add_argument("--workers", type=int, default=2, help="chunks processed side by side")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    clean_path = os.path.abspath(a.input)
    if not os.path.exists(clean_path):
        sys.exit("Run prepare.py first.")
    out_dir = os.path.abspath(a.output_dir) if a.output_dir else os.path.dirname(clean_path)
    os.makedirs(out_dir, exist_ok=True)
    header = pd.read_csv(clean_path, nrows=0).columns
    missing = [c for c in ("post_id", "date", "text") if c not in header]
    if missing:
        sys.exit(f"Missing required columns {missing}. Found {list(header)}")
    use = [c for c in ("post_id", "user_id", "date", "text") if c in header]
    df = pd.read_csv(clean_path, usecols=use, parse_dates=["date"],
                     dtype={"post_id": str, "text": str})
    log.info("Loaded %d posts", len(df))

    if df.empty:
        sys.exit("No posts in the cleaned data.")

    split = df["date"].quantile(0.8).normalize()
    split -= pd.Timedelta(days=split.weekday())
    train = df["date"] < split
    if not train.any():
        train = pd.Series(True, index=df.index)
    has_later = bool((~train).any())
    n_train = int(train.sum())

    log.info("Loading BERTopic")
    used_bertopic = False
    if n_train >= 2:
        try:
            vectors = embed(df["text"].tolist(), a.workers)
            from bertopic import BERTopic
            from umap import UMAP
            min_size = max(2, min(a.min_size, n_train))
            n_neighbors = max(2, min(15, n_train - 1))
            n_components = max(1, min(5, max(1, n_train - 2)))
            model = BERTopic(
                min_topic_size=min_size, verbose=True,
                nr_topics=a.topics + 1 if a.topics else None,
                umap_model=UMAP(n_neighbors=n_neighbors, n_components=n_components, min_dist=0.0,
                                metric="cosine", random_state=42),
            )
            log.info("Clustering %d training posts (no percentage here, watch the log)", n_train)
            learned, _ = model.fit_transform(df.loc[train, "text"].tolist(),
                                             vectors[train.to_numpy()])
            later = np.array([], dtype=int)
            if has_later:
                log.info("Labelling %d later posts", (~train).sum())
                later, _ = model.transform(df.loc[~train, "text"].tolist(),
                                           vectors[(~train).to_numpy()])
            ids = np.empty(len(df), dtype=int)
            ids[train.to_numpy()] = learned
            if has_later:
                ids[(~train).to_numpy()] = later
            os.makedirs("models", exist_ok=True)
            model.save("models/bertopic_model")
            if (ids == -1).all():
                df["topic_id"] = 0
                df["topic"] = "topic_0"
            else:
                df["topic_id"] = ids
                names = model.get_topic_info().set_index("Topic")["Name"].to_dict()
                names[-1] = "unassigned"
                df["topic"] = df["topic_id"].map(names).fillna("topic_0")
            used_bertopic = True
        except Exception as exc:
            log.warning("BERTopic could not fit this dataset (%s); using one topic.", exc)

    if not used_bertopic:
        df["topic_id"] = 0
        df["topic"] = "topic_0"

    df["set"] = train.map({True: "train", False: "test"})

    log.info("Arranging into weeks")
    day = df["date"].dt.tz_localize(None).dt.normalize()
    df["week_start"] = day - pd.to_timedelta(day.dt.weekday, unit="D")
    first, last = df["week_start"].min(), df["week_start"].max()
    if day.min() > first: first += pd.Timedelta(weeks=1)
    if day.max().weekday() < 6: last -= pd.Timedelta(weeks=1)
    if first > last:
        first, last = df["week_start"].min(), df["week_start"].max()
    weeks = pd.date_range(first, last, freq="7D")
    table = pd.crosstab(df["week_start"], df["topic"]).reindex(weeks, fill_value=0)
    table.index.name = "week_start"
    df.to_csv(os.path.join(out_dir, "posts_with_topics.csv"), index=False)
    table.to_csv(os.path.join(out_dir, "weekly_topics.csv"))
    if "user_id" in df:
        planner_data = os.path.join(os.path.dirname(os.path.dirname(__file__)), "BudgetPlanner", "data")
        os.makedirs(planner_data, exist_ok=True)
        df[["user_id", "date", "topic"]].to_csv(os.path.join(planner_data, "post_topics.csv"), index=False)

    top = table.drop(columns="unassigned", errors="ignore").sum().nlargest(8).index
    if len(top):
        try:
            ax = table[top].plot(figsize=(11, 6), marker="o")
            ax.axvline(split.tz_localize(None), color="gray", linestyle="--")
            ax.set_ylabel("posts per week")
            ax.legend(fontsize=8)
            ax.figure.tight_layout()
            os.makedirs("report", exist_ok=True)
            ax.figure.savefig("report/weekly_topics.png", dpi=120)
        except Exception as exc:
            log.warning("Could not draw weekly topic chart (%s).", exc)
    log.info("Done: %d topics, %d unassigned posts. Next: python train.py data/weekly_topics.csv",
             df.loc[df.topic_id >= 0, "topic_id"].nunique(), (df.topic_id == -1).sum())

if __name__ == "__main__":
    main()
