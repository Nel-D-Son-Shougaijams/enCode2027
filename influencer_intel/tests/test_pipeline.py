"""Software tests on synthetic data. They prove the code runs, NOT that the model is accurate."""
import pathlib, subprocess, sys, tempfile
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import build_examples, conformal_q, feature_names  # noqa: E402


def synthetic(n_creators=60, n_posts=40):
    """Generate synthetic creators and posts with usernames to verify stripping."""
    rng = np.random.default_rng(1)
    rows = []
    for c in range(n_creators):
        base = rng.uniform(6, 11)
        for i in range(n_posts):
            views = int(np.exp(base + rng.normal(0, .5)))
            rows.append(dict(post_id=f"p{c}_{i}", user_id=f"u{c}", username=f"name{c}", caption="hi #a?",
                             date=str(pd.Timestamp("2025-01-01") + pd.Timedelta(days=i * 4 + c % 4)),
                             views=views, likes=views // 20, comments=views // 200, shares=views // 500,
                             followers=int(np.exp(base) * 3)))
    return pd.DataFrame(rows)


def test_no_leakage():
    """Changing future outcomes must not change features built at or before the cutoff."""
    df = synthetic(5, 25)
    df["date"] = pd.to_datetime(df.date, utc=True)
    cut = df.date.quantile(.5)
    changed = df.copy()
    changed.loc[changed.date >= cut, ["views", "likes", "comments", "shares"]] *= 100
    a, b = build_examples(df, "views"), build_examples(changed, "views")
    cols = feature_names(a, "caption") + ["usual"]
    a, b = a[a.date <= cut], b[b.date <= cut]  # posts at the cut itself must not see themselves
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))


def test_conformal_rank():
    """Check the finite-sample conformal quantile formula on a small sample."""
    assert conformal_q(np.arange(1, 10), 0.8) == 8


def test_end_to_end():
    """Run prepare, train, infer and evaluate on synthetic data and check outputs."""
    with tempfile.TemporaryDirectory() as d:
        raw = synthetic()
        raw = pd.concat([raw, raw.head(3)])
        raw.to_csv(f"{d}/raw.csv", index=False)

        def run(script, *args):
            """Run a pipeline script in the temporary directory and fail on a non-zero exit."""
            r = subprocess.run([sys.executable, str(ROOT / script), *args], cwd=d, capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-2000:]

        run("prepare.py", "--input", "raw.csv")
        assert "username" not in pd.read_csv(f"{d}/data/clean.csv").columns
        run("train.py")
        run("evaluate.py", "--budget", "100000")
        run("evaluate.py", "--export-llm", "5", "--budget", "100000")
        run("evaluate.py", "--variant", "caption", "--report", "cap.md")
        run("infer.py", "--history", "data/clean.csv", "--output", f"{d}/predictions/predictions.csv", "--hide-names")
        out = pd.read_csv(f"{d}/predictions/predictions.csv")
        assert len(out) == 60 and (out.status == "ok").all()
        assert (out.lower_bound <= out.predicted_relative_performance).all()
        assert (out.upper_bound >= out.predicted_relative_performance).all()
        assert "username" not in out.columns
        assert out.user_id.str.startswith("creator_").all()
        assert "| Most followed |" in open(f"{d}/report/EVALUATION_REPORT.md").read()
        pd.DataFrame({"user_id": ["u1"], "caption": ["new drop #ad"]}).to_csv(f"{d}/plans.csv", index=False)
        run("infer.py", "--history", "data/clean.csv", "--plans", "plans.csv",
            "--output", f"{d}/predictions/predictions.csv")
        run("prepare.py", "--input", "raw.csv", "--metric", "likes")
        run("train.py", "--metric", "likes")
        run("infer.py", "--history", "data/clean.csv", "--output", f"{d}/predictions/predictions.csv")


if __name__ == "__main__":
    for t in (test_no_leakage, test_conformal_rank, test_end_to_end):
        t()
        print("PASS", t.__name__)
