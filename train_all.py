"""Train Trend Scout, Influencer Intel and anomaly detection from one CSV, then evaluate them.

    python train_all.py path/to/posts.csv
Needs train_large.py next to it (chunked reading, sampling and ID hiding).
Cleaned data goes to a temporary folder; logs and reports go to outputs/.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
from tqdm import tqdm

import train_large as big

ROOT = Path(__file__).resolve().parent
TREND, INTEL, AUDIT = ROOT / "trend", ROOT / "influencer_intel", ROOT / "CampaignAuditor" / "anomaly_detection"
OUT = ROOT / "outputs"
LOGS, REPORTS = OUT / "logs", OUT / "evaluation"
STEPS = {"trend": 3, "intel": 3, "anomaly": 3}
running, finished = set(), {}
bar = None


def show():
    """Refresh the progress bar with currently running steps."""
    bar.set_postfix_str("running: " + ", ".join(sorted(running)) if running else "", refresh=False)
    bar.refresh()


def tick(stop):
    """Periodically refresh the progress bar until the stop event is set."""
    while not stop.wait(1):     # keep the clock moving during long steps
        show()


def find_gpu():
    """Return a usable CUDA GPU name, or warn when nvidia-smi exists but torch cannot use it."""
    code = "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    name = r.stdout.strip()
    if not name and shutil.which("nvidia-smi"):
        print("An NVIDIA GPU may be present, but this PyTorch install cannot use it (see pytorch.org).")
    return name


def find_npu():
    """Detect a local NPU device for informational output."""
    if os.name == "nt":
        cmd = ["powershell", "-NoProfile", "-Command",
               "(Get-PnpDevice -PresentOnly | Where-Object FriendlyName -match 'NPU|AI Boost').FriendlyName"]
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""
    return "Linux accelerator" if glob.glob("/dev/accel/accel*") else ""


def run(log, env, cwd, script, *args):
    """Run one script, writing its output to this pipeline's log file."""
    if not script.exists():
        raise RuntimeError(f"Missing file: {script}")
    started = time.time()
    label = f"{script.parent.name}/{script.name}"
    running.add(label)
    show()
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n=== {script.name} ===\n")
        f.flush()
        code = subprocess.call([sys.executable, str(script), *map(str, args)], cwd=cwd, env=env,
                               stdout=f, stderr=subprocess.STDOUT)
    running.discard(label)
    if code:
        raise RuntimeError(f"{script.name} failed, see {log}")
    finished[log.stem] = finished.get(log.stem, 0) + 1
    bar.update(1)
    bar.write(f"  done  {label} ({(time.time() - started) / 60:.1f} min)")


def trend(tmp, log, env, gpu):
    """Train Trend Scout in a temporary directory and copy models, reports and weekly counts back."""
    work = tmp / "trend"      # the Trend scripts write relative to the current folder, so run them here
    work.mkdir()
    run(log, env, work, TREND / "prepare.py", tmp / "topic_sample.csv")
    run(log, env, work, TREND / "topics.py", "--workers", 1 if gpu else 2)
    run(log, env, work, TREND / "train.py", "data/weekly_topics.csv")   # prints its own final test
    shutil.copytree(work / "models", TREND / "models", dirs_exist_ok=True)
    shutil.copytree(work / "report", TREND / "report", dirs_exist_ok=True)
    (TREND / "data").mkdir(exist_ok=True)
    shutil.copy(work / "data" / "weekly_topics.csv", TREND / "data")    # counts only; infer.py needs it


def intel(tmp, log, env, gpu):
    """Prepare, train and evaluate Influencer Intel on the creator sample."""
    clean, model = tmp / "intel_clean.csv", INTEL / "models" / "influencer_intel.joblib"
    model.parent.mkdir(parents=True, exist_ok=True)
    run(log, env, INTEL, INTEL / "prepare.py", "--input", tmp / "creator_sample.csv", "--output", clean,
        "--report", REPORTS / "intel_data.md")
    run(log, env, INTEL, INTEL / "train.py", "--data", clean, "--model", model,
        "--report", REPORTS / "intel_model.md")
    run(log, env, INTEL, INTEL / "evaluate.py", "--data", clean, "--model", model,
        "--report", REPORTS / "intel_evaluation.md")


def anomaly(tmp, log, env, gpu):
    """Prepare, train and evaluate Campaign Auditor anomaly detection on the creator sample."""
    clean, model = tmp / "anomaly_clean.csv", AUDIT / "models" / "auditor.joblib"
    model.parent.mkdir(parents=True, exist_ok=True)
    run(log, env, AUDIT, AUDIT / "prepare.py", "--input", tmp / "creator_sample.csv", "--output", clean,
        "--report", REPORTS / "anomaly_data.md")
    run(log, env, AUDIT, AUDIT / "train.py", "--data", clean, "--model", model,
        "--report", REPORTS / "anomaly_model.md")
    run(log, env, AUDIT, AUDIT / "evaluate.py", "--data", clean, "--model", model,
        "--report", REPORTS / "anomaly_evaluation.md")


def main():
    """Sample a large input once, train all pipelines concurrently and write logs/reports."""
    ram = psutil.virtual_memory()
    scale = ram.total / (8 * big.GB)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--map", nargs="*", default=[], help="yourname=expectedname")
    p.add_argument("--jobs", type=int, help="pipelines to run at once (default: depends on free RAM)")
    p.add_argument("--cpu", action="store_true", help="do not use the GPU")
    p.add_argument("--temp", help="where to make the temporary folder (a drive with free space)")
    p.add_argument("--chunk-rows", type=int, default=int(50_000 * scale))
    p.add_argument("--creator-rows", type=int, default=int(100_000 * scale))
    p.add_argument("--topic-rows", type=int, default=int(40_000 * scale))
    a = p.parse_args()
    a.mapping = dict(m.lower().split("=", 1) for m in a.map)
    source = Path(a.csv).resolve()
    if not source.is_file():
        raise SystemExit(f"File not found: {source}")

    gpu = "" if a.cpu else find_gpu()
    npu = find_npu()
    print(f"GPU: {gpu or 'not used'} (used for caption embeddings; the other models train on the CPU)")
    if npu:
        print(f"NPU found ({npu}), but these training libraries cannot use it.")
    jobs = max(1, min(3, a.jobs or int(ram.available / (3.5 * big.GB))))
    threads = max(1, (os.cpu_count() or 2) // jobs)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": str(threads),
           "MKL_NUM_THREADS": str(threads), "LOKY_MAX_CPU_COUNT": str(threads)}
    if a.cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    print(f"Running {jobs} pipeline(s) at once, {threads} CPU thread(s) each.")

    started = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="spenditright_", dir=a.temp))
    big.WORK = tmp
    big.read_all(a, [source])       # one pass over the file; writes the two samples into tmp
    LOGS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    def attempt(item):
        """Run one pipeline, logging failures and updating the progress bar."""
        name, pipeline = item
        log = LOGS / f"{name}.log"
        log.write_text("", encoding="utf-8")
        try:
            pipeline(tmp, log, env, gpu)
            return name, "ok"
        except (RuntimeError, OSError) as e:
            bar.write(f"  FAILED {name}: {e}")
            bar.update(STEPS[name] - finished.get(name, 0))   # its remaining steps are skipped
            return name, f"FAILED: {e}"

    global bar
    bar = tqdm(total=sum(STEPS.values()), desc="Training", dynamic_ncols=True,
               bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} steps [{elapsed}] {postfix}")
    stop = threading.Event()
    threading.Thread(target=tick, args=(stop,), daemon=True).start()
    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(attempt, [("trend", trend), ("intel", intel), ("anomaly", anomaly)]))

    stop.set()
    show()
    bar.close()
    print(f"\nFinished in {(time.time() - started) / 60:.1f} min")
    for name, result in results:
        print(f"  {name:8s} {result}")
    print(f"Reports: {REPORTS}\nTrend test score: end of {LOGS / 'trend.log'}\nCleaned data: {tmp}")
    if any(result != "ok" for _, result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()