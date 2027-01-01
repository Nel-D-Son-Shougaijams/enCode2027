"""Common entry point. Runs either component in its own process, so their same-named modules do not clash.
    python campaign_auditor.py anomaly infer --hide-names
    python campaign_auditor.py content infer --brief brief.json
"""
import subprocess
import sys
from pathlib import Path

PARTS = {"anomaly": "anomaly_detection", "content": "content_classification"}

if len(sys.argv) < 3 or sys.argv[1] not in PARTS or sys.argv[2] not in ("prepare", "train", "infer", "evaluate"):
    raise SystemExit(__doc__)
script = Path(__file__).parent / PARTS[sys.argv[1]] / f"{sys.argv[2]}.py"
if not script.exists():
    raise SystemExit(f"{sys.argv[1]} has no '{sys.argv[2]}' step")
raise SystemExit(subprocess.call([sys.executable, str(script), *sys.argv[3:]]))
