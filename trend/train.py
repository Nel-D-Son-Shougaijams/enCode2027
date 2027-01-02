"""Sliding-window training: pick the best model on past weeks, test it, save it.
   python train.py data/weekly_topics.csv"""
import logging, os, sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from tqdm import tqdm
import argparse, os, re, sys


H = 4   # weeks to predict
log = logging.getLogger("train")

def features(Y, origin, w):
    """One row per topic, using only the w weeks ending at `origin`."""
    logs = np.log1p(Y[origin - w + 1: origin + 1]).T
    share = Y[origin] / max(Y[origin].sum(), 1)
    return np.column_stack([logs - logs[:, -1:], logs[:, -1], share])

def windows(Y, end, w):
    """Slide over weeks 0..end. Input: w weeks. Answer: change over the next H weeks."""
    X, T = [], []
    for t in range(w - 1, end - H + 1):
        X.append(features(Y, t, w))
        T.append((np.log1p(Y[t + 1: t + H + 1]) - np.log1p(Y[t])).T)
    return np.vstack(X), np.vstack(T)

def candidates():
    """name -> list of estimators to average (empty list = simple rule)."""
    out = {"repeat_last_week": [], "average_4": []}
    for a in (0.3, 1.0, 10.0):
        out[f"ridge_{a}"] = [Ridge(alpha=a)]
    trees = lambda: ExtraTreesRegressor(n_estimators=200, min_samples_leaf=3, random_state=42)
    out["extra_trees"] = [trees()]
    out["ridge_plus_trees"] = [Ridge(alpha=1.0), trees()]
    return out

def fit(name, Y, end, w):
    """Fit the named forecaster candidates on history up to end and return a model bundle."""
    models = candidates()[name]
    if models:
        X, T = windows(Y, end, w)
        for m in models:
            m.fit(X, T)
    return {"name": name, "window": w, "models": models}

def forecast(bundle, Y, origin):
    """Predict weeks origin+1 .. origin+H. Returns [H, topics]."""
    if bundle["name"] == "average_4":
        return np.tile(Y[origin - 3: origin + 1].mean(axis=0), (H, 1))
    if not bundle["models"]:
        return np.tile(Y[origin], (H, 1))
    X = features(Y, origin, bundle["window"])
    change = np.mean([m.predict(X) for m in bundle["models"]], axis=0)
    return np.expm1(np.log1p(Y[origin])[:, None] + change).clip(0).T

def score(name, Y, origins, w):
    """Walk forward: retrain at each origin. Total miss / total posts."""
    miss = total = 0.0
    for o in origins:
        real = Y[o + 1: o + H + 1]
        miss += np.abs(forecast(fit(name, Y, o, w), Y, o) - real).sum()
        total += real.sum()
    return miss / max(total, 1)

def load_table(path):
    """Read a weekly topic table indexed by week_start, dropping unassigned posts."""
    t = pd.read_csv(path, index_col="week_start", parse_dates=True)
    return t.drop(columns="unassigned", errors="ignore")

def main():
    """Run walk-forward validation, report final test scores, and save the trained forecaster."""
    p = argparse.ArgumentParser()
    p.add_argument("data")
    a = p.parse_args()
    dataset = a.data
    if not dataset:
        sys.exit("no dataset found or given")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    table = load_table(dataset)
    if len(table) == 0:
        table = pd.DataFrame({"topic_0": [0.0]},
                             index=pd.DatetimeIndex([pd.Timestamp.now().normalize()],
                                                    name="week_start"))
    if table.shape[1] == 0:
        table = table.assign(topic_0=0.0)
    Y, n = table.to_numpy(float), len(table)
    n_test = max(H, round(n * 0.2))
    dev = n - n_test                       # model choice never sees the test weeks
    sizes = [w for w in (4, 6, 8, 12) if w <= dev - 2 * H - 2]

    results = []
    if sizes:
        val = range(max(sizes) + H - 1, dev - H)     # same validation weeks for everyone
        log.info("%d weeks, %d topics. Last %d weeks kept for the final test", n, table.shape[1], n_test)
        trials = [(name, w) for name in candidates() for w in sizes]
        results = [(score(name, Y, val, w), name, w) for name, w in tqdm(trials, desc="Trying models")]
        best_score, best, w = min(results)
        log.info("Best on validation: %s, window %d (miss %.0f%%)", best, w, best_score * 100)

        test = range(dev - 1, n - H)
        report = {name: score(name, Y, test, w) for name in dict.fromkeys([best, "repeat_last_week", "average_4"])}
        print(f"\nFinal test on {len(test)} window(s), typical miss (lower is better):")
        for name, miss in report.items():
            print(f"  {name:18s} {miss:.0%}")
        bundle = fit(best, Y, n - 1, w)        # retrain on everything before saving
        test_miss = report[best]
    elif n >= H + 1:
        log.info("Only %d week(s): training the forecaster without a held-out validation period.", n)
        best, w = "ridge_1.0", 1
        bundle = fit(best, Y, n - 1, w)
        test_miss = float("nan")
    else:
        log.info("Only %d week(s): saving a repeat-last-week forecast.", n)
        best, w = "repeat_last_week", min(4, n)
        bundle = {"name": best, "window": w, "models": []}
        test_miss = 0.0

    bundle.update(topics=list(table.columns), test_miss=test_miss,
                  trained_until=str(table.index[-1].date()))
    os.makedirs("models", exist_ok=True)
    os.makedirs("report", exist_ok=True)
    joblib.dump(bundle, "models/forecaster.joblib")
    pd.DataFrame(results, columns=["validation_miss", "model", "window"]).sort_values(
        "validation_miss").to_csv("report/validation.csv", index=False)
    log.info("Saved models/forecaster.joblib and report/validation.csv")

if __name__ == "__main__":
    main()
