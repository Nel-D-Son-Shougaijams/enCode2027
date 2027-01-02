"""Optimizer and rule tests; no agents needed."""
import itertools
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from baselines import most_followed  # noqa: E402
from config import load_config  # noqa: E402
from constraints import check_plan, cost_per_post, validate_config  # noqa: E402
from optimizer import Infeasible, optimize  # noqa: E402

cfg = load_config()


def test_rate_card():
    """Check follower thresholds map to the expected rate-card price."""
    for f, c in [(0, 5000), (9999, 5000), (10000, 12000), (50000, 40000), (250000, 120000),
                 (999999, 120000), (1000000, 300000)]:
        assert cost_per_post(f, cfg["rate_card"]) == c


def make(rng, n):
    """Generate random candidate creators with valid followers and prices."""
    f = rng.choice([5000, 20000, 90000, 400000, 2000000], n)
    return [dict(user_id=f"c{i}", followers=int(f[i]), cost_per_post=cost_per_post(f[i], cfg["rate_card"]),
                 value_per_post=float(rng.uniform(1, 100) * cost_per_post(f[i], cfg["rate_card"]) ** 0.8))
            for i in range(n)]


def brute(c, conf):
    """Enumerate all post counts up to three to find the optimal feasible value."""
    best = None
    for posts in itertools.product(range(4), repeat=len(c)):
        picks = [dict(r, posts=p) for r, p in zip(c, posts) if p]
        if all(check_plan(picks, conf).values()):
            v = sum(r["value_per_post"] * sum(conf["diminishing"][:r["posts"]]) for r in picks)
            best = v if best is None or v > best else best
    return best


def test_matches_brute_force():
    """Compare the MILP solver with brute force on random small instances."""
    rng = np.random.default_rng(0)
    solved = 0
    for t in range(40):
        c, conf = make(rng, 6), load_config(budget=float(rng.choice([60000, 300000, 600000, 1000000, 2000000])))
        expected = brute(c, conf)
        try:
            alloc = optimize(c, conf)
        except Infeasible:
            assert expected is None
            continue
        picks = [dict(r, posts=alloc[r["user_id"]]) for r in c if r["user_id"] in alloc]
        assert all(check_plan(picks, conf).values())
        got = sum(r["value_per_post"] * sum(conf["diminishing"][:r["posts"]]) for r in picks)
        assert np.isclose(got, expected, rtol=1e-6), (t, got, expected)
        solved += 1
    assert solved > 15


def expect(error, fn):
    """Assert that calling fn raises the expected exception class."""
    try:
        fn()
    except error:
        return
    raise AssertionError("expected " + error.__name__)


def test_edge_cases():
    """Check infeasible and invalid configurations raise the expected errors."""
    c = make(np.random.default_rng(1), 6)
    expect(Infeasible, lambda: optimize(c[:3], cfg))
    expect(Infeasible, lambda: optimize(c, load_config(budget=1000)))
    expect(Infeasible, lambda: optimize(c, load_config(require_creators=["nobody"])))
    expect(ValueError, lambda: validate_config(load_config(budget=-1)))
    expect(ValueError, lambda: load_config(brief={"constraints": {"typo": 1}}))


def test_most_followed():
    """Check the most-followed baseline satisfies plan constraints other than the creator minimum."""
    c = make(np.random.default_rng(2), 8)
    alloc = most_followed(c, cfg)
    picks = [dict(r, posts=alloc[r["user_id"]]) for r in c if r["user_id"] in alloc]
    checks = check_plan(picks, cfg)
    assert all(v for k, v in checks.items() if k != "min_creators")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
