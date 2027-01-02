"""Clean one supplied dataset for every downstream pipeline.

Usage:
    python pipeline/clean_data.py --input posts.csv --brief brief.json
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


def main():
    """Validate inputs, clean data for all pipelines and copy the brief into the output dir."""
    parser = argparse.ArgumentParser(description="Clean one dataset for all pipelines.")
    parser.add_argument("--input", required=True, type=Path, help="raw posts CSV")
    parser.add_argument("--brief", required=True, type=Path, help="campaign brief JSON")
    parser.add_argument("--output-dir", default="pipeline_data", type=Path)
    args = parser.parse_args()

    source = args.input.resolve()
    brief = args.brief.resolve()
    output = args.output_dir.resolve()
    if not source.is_file():
        parser.error(f"Input dataset not found: {source}")
    if not brief.is_file():
        parser.error(f"Campaign brief not found: {brief}")

    trend_clean = output / "trend" / "clean.csv"
    intel_clean = output / "influencer_intel" / "clean.csv"
    auditor_dir = output / "campaign_auditor"

    run([ROOT / "trend" / "prepare.py", source, "--output", trend_clean],
        ROOT / "trend")
    run([ROOT / "influencer_intel" / "prepare.py", "--input", source,
         "--output", intel_clean, "--report", output / "influencer_intel" / "DATA_REPORT.md"],
        ROOT / "influencer_intel")
    run([ROOT / "CampaignAuditor" / "run_pipeline.py", "--input", source,
         "--brief", brief, "--outdir", auditor_dir],
        ROOT / "CampaignAuditor")

    output.mkdir(parents=True, exist_ok=True)
    # Keep the tiny brief for reproducibility; do not duplicate the raw post file.
    shutil.copy2(brief, output / "brief.json")
    print(f"Cleaned datasets written to {output}")


if __name__ == "__main__":
    main()
