"""Clean -> anomaly check -> content classification (every creator, once) -> separate the suspicious ones.

    python run_pipeline.py --input posts.csv --brief brief.json [--outdir PATH]
Training is separate; rerun on the saved clean file, for example:
    python anomaly_detection/train.py --data ../BudgetPlanner/data/auditor/clean.csv
Without a trained anomaly model, anomaly_assessment is filled with "Not checked" and content
classification still runs.
"""
import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def load(folder, *names):
    """Both folders have config.py, prepare.py etc., so import one folder at a time."""
    sys.path.insert(0, str(ROOT / folder))
    mods = [importlib.import_module(n) for n in names]
    sys.path.remove(str(ROOT / folder))
    for py in (ROOT / folder).glob("*.py"):
        sys.modules.pop(py.stem, None)
    return mods


class SharedEmbedder:
    """Lets the content classifier use the anomaly detector's model and caption cache."""

    def __init__(self, embed):
        self.embed = embed

    def encode(self, texts):
        return self.embed(list(texts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--brief", required=True)
    p.add_argument("--outdir", default=str(ROOT.parent / "BudgetPlanner" / "data" / "auditor"))
    p.add_argument("--model", default=str(ROOT / "anomaly_detection" / "models" / "auditor.joblib"))
    p.add_argument("--map", nargs="*", default=[], help="source=target, e.g. view_count=views")
    p.add_argument("--dayfirst", action="store_true")
    p.add_argument("--config", help="optional content-classification settings JSON")
    p.add_argument("--hide-names", action="store_true")
    a = p.parse_args()
    brief = json.loads(Path(a.brief).read_text(encoding="utf-8"))
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    clean = out / "clean.csv"

    # 1. clean once
    cmd = [sys.executable, str(ROOT / "anomaly_detection" / "prepare.py"), "--input", a.input,
           "--output", str(clean), "--report", str(out / "DATA_REPORT.md")]
    cmd += (["--map", *a.map] if a.map else []) + (["--dayfirst"] if a.dayfirst else [])
    if subprocess.call(cmd):
        raise SystemExit("Cleaning failed.")

    a_config, a_features, a_infer = load("anomaly_detection", "config", "features", "infer")
    c_config, c_prepare, c_classifier = load("content_classification", "config", "prepare", "classifier")

    df = pd.read_csv(clean, dtype={"post_id": str, "user_id": str, "username": str, "caption": str})
    df["date"] = pd.to_datetime(df.date, utc=True, format="ISO8601")
    if "caption" not in df:
        raise SystemExit("A caption column is needed for content classification.")
    df["username"] = df["username"].fillna("") if "username" in df else ""
    if "caption_original" not in df:
        df["caption_original"] = df.caption
    df["caption"] = df.caption.fillna("").map(c_prepare.clean_text)  # both halves read identical text
    df["caption_clean"] = df.caption
    df.to_csv(clean, index=False, date_format="%Y-%m-%dT%H:%M:%S.%f%z")

    try:
        embed = a_features.Embedder("st")
    except Exception as e:
        raise SystemExit(f"Cannot load the caption model: {e}\nInstall requirements.txt and connect "
                         "to the internet for the first download.")

    # 2. anomaly check (only if it has been trained)
    checks = None
    if Path(a.model).exists():
        import joblib
        bundle = joblib.load(a.model)
        if bundle["embedder"] != "st":
            print("\nThe existing anomaly model uses the word-overlap fallback, not the sentence model; "
                  "skipping anomaly checks. Run anomaly_detection/train.py to retrain with the default encoder.\n")
        else:
            checks = a_infer.score(df, bundle, embed)
    else:
        print("\nNo trained anomaly model, so creators are marked 'not checked'. To train (50+ creators):\n"
              f'  python anomaly_detection/train.py --data "{clean}"\n')

    # 3. content classification for EVERY creator, once
    settings = c_config.load_settings(a.config)
    fit = pd.DataFrame(c_classifier.classify(df, brief, SharedEmbedder(embed), settings))
    fit = fit.rename(columns={"assessment": "campaign_assessment", "evidence": "content_evidence"})
    embed.save()

    # 4. merge and separate
    if checks is None:
        table = fit.assign(
            status="not checked",
            anomaly_assessment="Not checked",
            anomaly_evidence="Anomaly model not trained; anomaly checks were not run.",
        )
    else:
        checks = checks.rename(columns={"content_consistency_score": "caption_shift_score",
                                        "evidence": "anomaly_evidence", "overall_assessment": "anomaly_assessment"})
        table = fit.merge(checks.drop(columns=["username", "n_posts", "rank_score"]), on="user_id",
                          validate="one_to_one")
        status = table.anomaly_assessment.map({"Normal": "not flagged", "Needs review": "suspicious",
                                               "Highly suspicious": "suspicious"}).fillna("not checked")
        table["status"] = status
    first = ["user_id", "username", "status", "content_fit_score", "avoid_topic_risk_score",
             "content_consistency_score", "campaign_assessment"]
    table = table[first + [c for c in table.columns if c not in first]]
    if a.hide_names:
        alias = table.user_id.map(lambda u: "creator_" + hashlib.sha256(u.encode()).hexdigest()[:8])
        table["user_id"] = table["username"] = alias
        print(f"Note: quoted captions may still identify creators, and {clean} has real names.")
    for col in table.columns:
        table[col] = table[col].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
    suspicious = table[table.status == "suspicious"]
    for name, part in [("all_creators", table), ("suspicious", suspicious),
                       ("not_flagged", table[table.status != "suspicious"])]:
        part.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"{len(table)} creators scored once; {len(suspicious)} suspicious. Results in {out}")


if __name__ == "__main__":
    main()
