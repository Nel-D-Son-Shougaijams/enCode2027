"""Text -> unit vectors, cached on disk so unchanged text is never encoded twice."""
import hashlib
from pathlib import Path

import numpy as np

from config import CACHE_DIR, DEFAULTS, log


class Embedder:
    """Cached text encoder mapping captions to unit-length vectors."""
    def __init__(self, model_name=DEFAULTS["model"], cache_dir=CACHE_DIR, encoder=None):
        """encoder: optional function(list[str]) -> array, used by tests instead of the model."""
        self.model_name, self._encoder = model_name, encoder
        slug = hashlib.sha256(model_name.encode()).hexdigest()[:10]
        self.path = Path(cache_dir) / f"cache_{slug}.npz"
        self.cache = {}
        if self.path.exists():
            with np.load(self.path) as z:
                self.cache = dict(zip(z["keys"].tolist(), z["vectors"]))

    def _encode(self, texts):
        """Lazily load the Sentence Transformers model and encode texts."""
        if self._encoder is None:  # load the model only when something new must be encoded
            try:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(self.model_name)
            except Exception as e:
                raise SystemExit(f"Cannot load {self.model_name}: {e}\nInstall requirements and connect "
                                 "to the internet for the first download.")
            self._encoder = lambda t: model.encode(t, batch_size=32, show_progress_bar=len(t) > 500)
        return np.asarray(self._encoder(texts), dtype=np.float32)

    def encode(self, texts):
        """Return cached or newly encoded unit vectors for non-empty texts."""
        texts = [t if isinstance(t, str) else "" for t in texts]
        if not texts or any(not t.strip() for t in texts):
            raise ValueError("encode() needs a non-empty list of non-empty texts")
        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        new = {k: t for k, t in zip(keys, texts) if k not in self.cache}
        if new:
            log.info("Encoding %d new texts (%d reused)", len(new), len(texts) - len(new))
            vec = self._encode(list(new.values()))
            vec = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
            self.cache.update(zip(new, vec))
        return np.stack([self.cache[k] for k in keys])

    def save(self):
        """Write the embedding cache to disk."""
        if self.cache:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.path, keys=np.array(list(self.cache)),
                                vectors=np.stack(list(self.cache.values())))
