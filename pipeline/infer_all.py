"""Clean supplied data and run inference for every pipeline.

Uses the trained Trend Scout, Influencer Intel and Campaign Auditor models. The cleaned
Campaign Auditor output already includes content classification and, when a model exists,
the anomaly check, so the combined result is copied to the planner handoff location.

Usage:
    python pipeline/infer_all.py --input posts.csv --brief brief.json
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(command, cwd):
    """Run a Python script in cwd and raise on failure."""
    subprocess.run([sys.executable, *map(str, command)], cwd=cwd, check=True)


def copy_or_remove(source, target):
    """Copy a handoff file if it exists, otherwise remove any stale target."""
    if source.exists():
        shutil.copy2(source, target)
    elif target.exists():
        target.unlink()


def main():
    """Clean inputs, run all inference steps and update canonical planner handoffs."""
    parser = argparse.ArgumentParser(description="Clean data and run all inference pipelines.")
    parser.add_argument("--input", required=True, type=Path, help="raw posts CSV")
    parser.add_argument("--brief", required=True, type=Path, help="campaign brief JSON")
    parser.add_argument("--output-dir", default="pipeline_data", type=Path)
    args = parser.parse_args()

    source = args.input.resolve()
    brief = args.brief.resolve()
    output = args.output_dir.resolve()
    run([ROOT / "pipeline" / "clean_data.py", "--input", source,
         "--brief", brief, "--output-dir", output], ROOT)

    planner_data = ROOT / "BudgetPlanner" / "data"
    planner_data.mkdir(parents=True, exist_ok=True)

    # Trend Scout: label the new posts with the trained BERTopic model, do not refit it.
    # infer.py writes trends.csv, trend_predictions.csv and (when available) post_topics.csv.
    run([ROOT / "trend" / "infer.py", "--posts", output / "trend" / "clean.csv"],
        ROOT / "trend")

    # Influencer Intel: the planner handoff is the single saved prediction file.
    intel_output = planner_data / "intel.csv"
    run([ROOT / "influencer_intel" / "infer.py",
         "--history", output / "influencer_intel" / "clean.csv",
         "--model", ROOT / "influencer_intel" / "models" / "influencer_intel.joblib",
         "--output", intel_output],
        ROOT / "influencer_intel")

    # Campaign Auditor: clean_data already produced the combined creator table.
    auditor_output = output / "campaign_auditor"
    combined = auditor_output / "all_creators.csv"
    if not combined.exists():
        raise SystemExit(f"Campaign Auditor did not produce {combined}")

    planner_auditor = planner_data / "auditor"
    planner_auditor.mkdir(parents=True, exist_ok=True)
    for name in ["all_creators.csv", "suspicious.csv", "not_flagged.csv", "DATA_REPORT.md"]:
        copy_or_remove(auditor_output / name, planner_auditor / name)

    print(f"Planner handoffs updated in {planner_data}; run data is in {output}")


if __name__ == "__main__":
    main()
