"""Logic tests with a word-overlap stand-in for the model. They say nothing about accuracy."""
import pathlib, sys, tempfile
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "content_classification"))
from classifier import classify  # noqa: E402
from config import DEFAULTS  # noqa: E402
from embeddings import Embedder  # noqa: E402
from prepare import prepare  # noqa: E402

vec = HashingVectorizer(n_features=512, stop_words="english")
calls = []


def stand_in(texts):
    """Deterministic hashing-based stand-in encoder that records batch sizes."""
    calls.append(len(texts))
    return vec.transform(texts).toarray()


def creator(uid, captions):
    """Build synthetic post rows for one creator with given captions."""
    return [dict(post_id=f"{uid}{i}", user_id=uid, username=uid, date=f"2026-01-01T{i % 24:02d}:00:00",
                 caption=c) for i, c in enumerate(captions)]


rows = (creator("steady", ["gaming laptop review"] * 100)
        + creator("once", ["gaming laptop review"] + ["cooking paneer dinner"] * 99)
        + creator("bet", ["gaming laptop review"] * 5 + ["casino betting"] * 5)
        + creator("silent", ["", None]))
df, report = prepare(pd.DataFrame(rows + rows[:1]))
assert report["removed_duplicate_post_id"] == 1
assert "username" not in df.columns
brief = {"desired_topics": ["gaming laptop"], "avoid_topics": ["casino betting"]}
with tempfile.TemporaryDirectory() as d:
    e = Embedder("stand-in", d, stand_in)
    r = {x["user_id"]: x for x in classify(df, brief, e, DEFAULTS)}
    assert all("username" not in x for x in r.values())
    assert r["steady"]["content_fit_score"] > 90 and r["once"]["content_fit_score"] < 5
    assert r["bet"]["avoid_post_count"] == 5 and r["bet"]["avoid_topic_risk_score"] > 70
    assert r["steady"]["avoid_topic_risk_score"] == 0
    assert r["silent"]["assessment"] == "Insufficient data"
    assert np.allclose(np.linalg.norm(e.encode(["gaming laptop"]), axis=1), 1)
    e.save()
    before = len(calls)
    classify(df, brief, Embedder("stand-in", d, stand_in), DEFAULTS)
    assert len(calls) == before, "cache must prevent re-encoding"
print("PASS content tests")
