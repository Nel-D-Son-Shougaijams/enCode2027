"""Clean supplied data and train all trainable models in sequence.

Usage:
    python pipeline/train_all.py --input posts.csv --brief brief.json
"""
import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(command, cwd):
    """Run a Python script in cwd and raise on failure."""
    subprocess.run([sys.executable, *map(str, command)], cwd=cwd, check=True)


def main():
    """Clean inputs and train Trend, Intel and anomaly models in sequence."""
    parser = argparse.ArgumentParser(description="Clean data and train all pipeline models.")
    parser.add_argument("--input", required=True, type=Path, help="raw posts CSV")
    parser.add_argument("--brief", required=True, type=Path, help="campaign brief JSON")
    parser.add_argument("--output-dir", default="pipeline_data", type=Path)
    args = parser.parse_args()

    output = args.output_dir.resolve()
    run([ROOT / "pipeline" / "clean_data.py", "--input", args.input.resolve(),
         "--brief", args.brief.resolve(), "--output-dir", output], ROOT)

    trend_clean = output / "trend" / "clean.csv"
    # Read and write run data in output/trend; only models/reports live in trend/.
    run([ROOT / "trend" / "topics.py", "--input", trend_clean,
         "--output-dir", output / "trend"], ROOT / "trend")
    run([ROOT / "trend" / "train.py", output / "trend" / "weekly_topics.csv"], ROOT / "trend")

    run([ROOT / "influencer_intel" / "train.py",
         "--data", output / "influencer_intel" / "clean.csv",
         "--model", ROOT / "influencer_intel" / "models" / "influencer_intel.joblib",
         "--report", ROOT / "influencer_intel" / "report" / "MODEL_REPORT.md"],
        ROOT / "influencer_intel")

    run([ROOT / "CampaignAuditor" / "anomaly_detection" / "train.py",
         "--data", output / "campaign_auditor" / "clean.csv",
         "--model", ROOT / "CampaignAuditor" / "anomaly_detection" / "models" / "auditor.joblib",
         "--report", ROOT / "CampaignAuditor" / "report" / "MODEL_REPORT.md"],
        ROOT / "CampaignAuditor" / "anomaly_detection")
    print(f"All trainable models saved; run data is in {output}")


if __name__ == "__main__":
    main()
