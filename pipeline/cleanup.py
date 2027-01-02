"""List or remove generated intermediate data files.

Keeps trained models, reports, example data, planner plans and the planner handoffs in
BudgetPlanner/data/ (only auditor/clean.csv is removed there). Run without --yes to preview:

    python pipeline/cleanup.py
    python pipeline/cleanup.py --yes
    python pipeline/cleanup.py --yes --private   # also removes assistant/private uploads
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGETS = [
    "pipeline_data",
    "assistant/runs/*/*/pipeline_data",
    "trend/data",
    "influencer_intel/data",
    "CampaignAuditor/anomaly_detection/data",
    "CampaignAuditor/content_classification/data",
    "CampaignAuditor/content_classification/embeddings",
    "CampaignAuditor/data",
    "BudgetPlanner/data/eval_work",
]
FILES = ["BudgetPlanner/data/auditor/clean.csv"]
PRIVATE = ["assistant/private"]


def paths(include_private):
    """Return generated intermediate paths, optionally including assistant private uploads."""
    found = []
    for pattern in TARGETS:
        found.extend(p for p in sorted(ROOT.glob(pattern)) if p.is_dir())
    for name in PRIVATE if include_private else []:
        path = ROOT / name
        if path.is_dir():
            found.append(path)
    found.extend(p for p in (ROOT / name for name in FILES) if p.is_file())
    return found


def size(path):
    """Return total byte size of a file or directory tree."""
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def remove(path):
    """Delete the contents of an intermediate path while preserving placeholder files."""
    if path.is_file():
        path.unlink()
        return
    for child in path.iterdir():
        if child.is_file() and child.name in (".keep", ".gitkeep"):
            continue
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink()


def human(n):
    """Format a byte count as a compact human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024


def main():
    """Print or delete generated intermediates according to --yes and --private."""
    p = argparse.ArgumentParser(description="Remove generated intermediate data; keep models and handoffs.")
    p.add_argument("--yes", action="store_true", help="actually delete (default: preview only)")
    p.add_argument("--private", action="store_true",
                   help="also delete assistant/private uploads and name mappings")
    a = p.parse_args()

    total = 0
    for path in paths(a.private):
        n = size(path)
        if not n:
            continue
        total += n
        print(f"{'remove' if a.yes else 'would remove'} {path.relative_to(ROOT)} ({human(n)})")
        if a.yes:
            remove(path)
    if not total:
        print("Nothing to clean.")
        return
    print(f"{'Removed' if a.yes else 'Would free'} {human(total)}.")
    if not a.yes:
        print("Run again with --yes to delete. Models, reports, example data and planner plans are kept.")


if __name__ == "__main__":
    main()
