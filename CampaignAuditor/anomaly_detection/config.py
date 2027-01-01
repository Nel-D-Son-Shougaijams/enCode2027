"""All paths and tunable settings."""
import logging
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
CLEAN = PKG / "data" / "clean.csv"
CACHE = PKG / "data" / "embedding_cache.npz"
MODEL = PKG / "models" / "auditor.joblib"
OUTPUT = ROOT / "data" / "audit.csv"
DATA_REPORT = ROOT / "report" / "DATA_REPORT.md"
MODEL_REPORT = ROOT / "report" / "MODEL_REPORT.md"
EVAL_REPORT = ROOT / "report" / "EVALUATION_REPORT.md"

SEED = 42
METRICS = ["views", "likes", "comments", "shares"]
MIN_POSTS = 8            # below this, spike and history checks say "not assessed"
RECENT = 5               # posts checked for content consistency
MIN_EARLIER = 5
SPIKE_DAYS = 14
FLAG_PCT = 0.97          # flag if more unusual than this share of reference creators
SPLIT = (0.4, 0.2, 0.4)  # creators: train / development / final test
EMBEDDER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("auditor")
