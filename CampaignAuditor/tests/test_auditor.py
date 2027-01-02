"""Software test on synthetic creators. Results say nothing about real-world accuracy."""
import pathlib, subprocess, sys, tempfile
import numpy as np
import pandas as pd

PKG = pathlib.Path(__file__).resolve().parents[1] / "anomaly_detection"
TOPICS = ["skincare sunscreen serum glow moisturiser routine face",
          "cricket match batting wicket stadium bowler score",
          "recipe cooking paneer spice kitchen dinner tasty",
          "laptop phone processor camera unboxing battery review",
          "travel mountain beach trek hotel flight sunset"]


def synthetic(n=150):
    """Generate synthetic creator histories with plausible metrics and usernames for stripping checks."""
    rng = np.random.default_rng(3)
    rows = []
    for c in range(n):
        base, words = rng.uniform(7, 12), TOPICS[c % 5].split()
        day = pd.Timestamp("2025-01-01")
        for i in range(36):
            day += pd.Timedelta(days=float(rng.gamma(4, 1)))
            v = int(np.exp(base + rng.normal(0, .4)))
            rows.append(dict(post_id=f"p{c}_{i}", user_id=f"u{c}", username=f"name{c}", date=str(day),
                             caption=" ".join(rng.choice(words, 4, replace=False)), views=v,
                             likes=v // 20, comments=v // 200, shares=v // 400))
    return pd.DataFrame(rows)


with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    synthetic().to_csv(d / "posts.csv", index=False)

    def run(script, *args):
        """Run a pipeline script and fail the test if it exits non-zero."""
        r = subprocess.run([sys.executable, str(PKG / script), *map(str, args)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2500:]

    run("prepare.py", "--input", d / "posts.csv", "--output", d / "c.csv", "--report", d / "data.md")
    clean = pd.read_csv(d / "c.csv")
    assert "username" not in clean.columns and "name" not in clean.columns
    run("train.py", "--data", d / "c.csv", "--model", d / "m.joblib", "--report", d / "model.md",
        "--embedder", "hashing")
    run("infer.py", "--data", d / "c.csv", "--model", d / "m.joblib", "--output", d / "out.csv")
    run("evaluate.py", "--data", d / "c.csv", "--model", d / "m.joblib", "--report", d / "eval.md")
    out = pd.read_csv(d / "out.csv")
    assert len(out) == 150 and out.user_id.nunique() == 150  # nobody removed
    assert "username" not in out.columns
    print(out.overall_assessment.value_counts().to_string())
    print((d / "eval.md").read_text())
    print("PASS")
