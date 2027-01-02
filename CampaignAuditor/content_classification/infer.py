"""Score every creator in a cleaned CSV against one campaign brief."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from classifier import classify
from config import CLEAN, OUTPUT_DIR, load_settings, log
from embeddings import Embedder
from prepare import load_clean


def main():
    """Score all creators for one brief and write JSON and CSV results."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(CLEAN))
    p.add_argument("--brief", required=True)
    p.add_argument("--output", default=str(OUTPUT_DIR / "content_fit"), help="path without extension")
    p.add_argument("--config")
    p.add_argument("--as-of")
    p.add_argument("--hide-names", action="store_true")
    a = p.parse_args()

    s = load_settings(a.config)
    brief = json.loads(Path(a.brief).read_text(encoding="utf-8"))
    embedder = Embedder(s["model"])
    results = classify(load_clean(a.data), brief, embedder, s, a.as_of)
    embedder.save()
    if a.hide_names:
        for r in results:
            alias = "creator_" + hashlib.sha256(r["user_id"].encode()).hexdigest()[:8]
            r["user_id"] = alias
        log.warning("Quoted captions and post IDs may still identify creators. Read before submitting.")
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    flat = [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
             for k, v in r.items()} for r in results]
    pd.DataFrame(flat).to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    log.info("Scored %d creators -> %s.csv / .json", len(results), out)


if __name__ == "__main__":
    main()
