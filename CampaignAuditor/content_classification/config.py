"""Settings. Any of the values in DEFAULTS can be overridden with --config settings.json."""
import json
import logging
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLEAN = HERE / "data" / "clean.csv"
CACHE_DIR = HERE / "embeddings"
OUTPUT_DIR = HERE.parent / "data" / "content_classification"

DEFAULTS = {
    "model": "sentence-transformers/all-MiniLM-L6-v2",  # English. For Hindi etc. use
    # "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    "relevant_threshold": 0.35,   # cosine similarity; starting guess, tune on labelled posts
    "avoid_threshold": 0.40,      # starting guess
    "half_life_days": 90,         # a post this old counts half as much...
    "min_weight": 0.25,           # ...but never less than this
    "avoid_saturation": 0.20,     # 20% matching posts = maximum risk
    "chunk_size": 5,
    "chunk_target": 0.4,          # a block of posts is "on topic" if 40% are relevant
    "min_posts": 5,
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("content")


def load_settings(path=None):
    """Load DEFAULTS merged with an optional JSON settings file, rejecting unknown keys."""
    s = dict(DEFAULTS)
    if path:
        extra = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(extra) - set(s)
        if unknown:
            raise SystemExit(f"Unknown settings: {sorted(unknown)}")
        s.update(extra)
    return s
