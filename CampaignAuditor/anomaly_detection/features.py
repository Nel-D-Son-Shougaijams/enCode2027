"""Creator features and the three detectors. Raw detector scores: larger = more unusual."""
import hashlib
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, HashingVectorizer

from config import CACHE, EMBEDDER, METRICS, MIN_EARLIER, MIN_POSTS, RECENT, SPIKE_DAYS, log


# ---------- text embeddings ----------
class Embedder:
    """Replaceable caption encoder. 'st' = Sentence Transformers, 'hashing' = word overlap only."""

    def __init__(self, backend="st", cache=CACHE):
        """Initialise the caption backend and load any cached embeddings."""
        self.backend, self.cache_path, self.cache = backend, cache, {}
        if backend == "st":
            from sentence_transformers import SentenceTransformer  # optional dependency
            self.model = SentenceTransformer(EMBEDDER)
            if cache.exists():
                with np.load(cache) as z:
                    self.cache = {k: z[k] for k in z.files}
        else:
            self.model = HashingVectorizer(n_features=2**13, stop_words="english", norm="l2")

    def __call__(self, texts):
        """Encode captions and return unit-normalised vectors, reusing cached values."""
        if self.backend != "st":
            return self.model.transform(texts).toarray()
        keys = [hashlib.sha256((EMBEDDER + t).encode()).hexdigest() for t in texts]
        new = {k: t for k, t in zip(keys, texts) if k not in self.cache}
        if new:
            vecs = self.model.encode(list(new.values()), normalize_embeddings=True, show_progress_bar=False)
            self.cache.update(zip(new, vecs))
        return np.array([self.cache[k] for k in keys])

    def save(self):
        """Persist the cached caption embeddings to disk."""
        if self.backend == "st" and self.cache:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.cache_path, **self.cache)


def make_embedder(backend):
    """Create a caption embedder, falling back to word-overlap hashing when auto fails."""
    if backend == "auto":
        try:
            return Embedder("st")
        except Exception as e:
            log.warning("Sentence Transformers unavailable (%s). Using word-overlap fallback, "
                        "which is much weaker and misses synonyms.", e)
            return Embedder("hashing")
    return Embedder(backend)


# ---------- detector 1: spikes and drops ----------
def spike_check(g):
    """A 14-day window where EVERY post is above (or below) the creator's other posts.
    Taking the weakest post in the window means one viral post does not trigger it."""
    if len(g) < MIN_POSTS:
        return np.nan, ""
    days = g["date"].to_numpy()
    windows = set()
    for i in range(len(g)):
        j = int(np.searchsorted(days, days[i] + np.timedelta64(SPIKE_DAYS, "D"), side="right"))
        # every run of 2+ posts starting here that fits in the window
        windows.update((i, k) for k in range(i + 2, j + 1) if k - i <= len(g) / 2)
    per_metric = {}
    for m in METRICS:
        if m not in g:
            continue
        x = np.log1p(g[m].to_numpy(float))
        ok = np.isfinite(x)
        if ok.sum() < MIN_POSTS:
            continue
        scores = {}
        for i, k in windows:
            inside = x[i:k][ok[i:k]]
            rest = np.concatenate([x[:i][ok[:i]], x[k:][ok[k:]]])
            if len(inside) < 2 or len(rest) < 4:
                continue
            med = np.median(rest)
            scale = max(1.4826 * np.median(np.abs(rest - med)), 0.25)
            up, down = inside.min() - med, med - inside.max()
            diff = up if up >= down else -down
            # longer consistent runs are stronger evidence
            scores[(i, k)] = (max(up, down, 0) / scale * np.sqrt(len(inside)), diff)
        if scores:
            per_metric[m] = scores
    if not per_metric:
        return np.nan, ""
    combined = {w: np.median([s[w][0] for s in per_metric.values() if w in s]) for w in sorted(windows)
                if any(w in s for s in per_metric.values())}
    best = max(combined, key=combined.get)
    i, k = best
    parts = [f"{m} {np.exp(s[best][1]):.1f}x usual (weakest post)" for m, s in per_metric.items()
             if best in s and s[best][0] > 0]
    ev = (f"{k - i} posts from {g.date.iloc[i].date()} to {g.date.iloc[k - 1].date()}: "
          + ", ".join(parts)) if parts else ""
    return float(combined[best]), ev


# ---------- detector 2: history completeness ----------
def history_check(g):
    """Longest gap compared with the creator's OWN other gaps. Cannot prove deletion."""
    if len(g) < MIN_POSTS:
        return np.nan, ""
    gaps = g["date"].diff().dt.total_seconds().to_numpy()[1:] / 86400
    i = int(np.argmax(gaps))
    others = np.delete(gaps, i)
    typical = max(np.median(others), 0.5)
    usual_long = np.quantile(others, 0.9)
    excess = max(gaps[i] - usual_long, 0) / typical
    ev = (f"No posts for {gaps[i]:.0f} days ({g.date.iloc[i].date()} to {g.date.iloc[i + 1].date()}). "
          f"Typical gap {np.median(others):.1f} days, 90th percentile {usual_long:.1f}. "
          f"About {gaps[i] / typical - 1:.0f} posts would normally fit. "
          "May be a genuine break or missing data.")
    return float(np.log1p(excess)), ev


# ---------- detector 3: content consistency ----------
def _sim(a, b):
    """Return cosine similarity between the mean vectors of two embedding sets."""
    u, v = a.mean(0), b.mean(0)
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / n) if n > 0 else 0.0


def _terms(captions, k=5):
    """Return the most frequent non-stopword terms in captions."""
    words = Counter(w for c in captions for w in set(re.findall(r"#?\w{3,}", c.lower()))
                    if w not in ENGLISH_STOP_WORDS)
    return ", ".join(w for w, _ in words.most_common(k))


def content_check(g, embed):
    """Is the last block of posts further from earlier content than earlier blocks ever were?"""
    if "caption" not in g or len(g) < RECENT + MIN_EARLIER:
        return np.nan, ""
    recent, earlier = g.iloc[-RECENT:], g.iloc[:-RECENT]
    old = [c for c in earlier.caption.fillna("") if c.strip()]
    new = [c for c in recent.caption.fillna("") if c.strip()]
    if len(old) < MIN_EARLIER or len(new) < 3:
        return np.nan, ""
    E, R = embed(old), embed(new)
    now = _sim(E, R)
    past = []
    for s in range(0, len(E) - len(new) + 1):
        rest = np.delete(E, range(s, s + len(new)), axis=0)
        if len(rest) >= 3:
            past.append(_sim(rest, E[s:s + len(new)]))
    if len(past) >= 3:
        med = np.median(past)
        score = max(med - now, 0) / (1.4826 * np.median(np.abs(np.array(past) - med)) + 0.05)
    else:
        med, score = None, max(0.5 - now, 0) * 4
    # a sustained earlier shift suggests a genuine change of direction
    note = ""
    if len(E) >= 15 and med is not None and _sim(E[:-5], E[-5:]) < med - 0.5 * (med - now):
        score *= 0.6
        note = " The shift began before these posts, so it may be a genuine change of direction."
    ev = (f"Similarity of last {len(new)} captions to earlier ones: {now:.2f}"
          + (f" (usually {med:.2f})" if med is not None else "")
          + f". Earlier words: {_terms(old)}. Recent words: {_terms(new)}.{note}")
    return float(score), ev


def check_creator(g, embed):
    """Run the spike, history and content detectors for one sorted creator history."""
    g = g.sort_values(["date", "post_id"]).reset_index(drop=True)
    return {"spike": spike_check(g), "history": history_check(g), "content": content_check(g, embed)}


# ---------- creator-level features for Isolation Forest ----------
def creator_features(g):
    """Build creator-level time and engagement features for the Isolation Forest."""
    g = g.sort_values(["date", "post_id"])
    f = {"n_posts": len(g)}
    gaps = g["date"].diff().dt.total_seconds().dropna() / 86400
    span = max((g.date.iloc[-1] - g.date.iloc[0]).total_seconds() / 86400, 1)
    f.update(gap_mean=gaps.mean(), gap_median=gaps.median(), gap_max=gaps.max(),
             gap_cv=gaps.std() / (gaps.mean() + 1e-9), gap_max_ratio=gaps.max() / (gaps.median() + 0.5),
             per_week=len(g) / span * 7, per_month=len(g) / span * 30.4)
    cut = len(g) * 2 // 3
    for m in METRICS:
        x = g[m] if m in g else pd.Series(np.nan, index=g.index)
        lx = np.log1p(x)
        f.update({f"{m}_mean": np.log1p(x.mean()), f"{m}_median": np.log1p(x.median()),
                  f"{m}_std": lx.std(), f"{m}_recent_shift": lx.iloc[cut:].median() - lx.iloc[:cut].median(),
                  f"{m}_peak": lx.max() - lx.median()})
        if m != "views":
            rate = x / g["views"].where(g["views"] > 0)
            f[f"{m}_rate"] = rate.median()
            f[f"{m}_rate_cv"] = rate.std() / (rate.mean() + 1e-9)
            f[f"{m}_rate_shift"] = rate.iloc[cut:].median() - rate.iloc[:cut].median()
    month = g.date.dt.tz_localize(None).dt.to_period("M").value_counts()
    f["monthly_count_cv"] = month.std() / (month.mean() + 1e-9) if len(month) > 1 else 0.0
    return f
