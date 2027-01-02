"""The three competition alterations. Used on copies only."""
import numpy as np
import pandas as pd

from config import METRICS, RECENT, SPIKE_DAYS

KINDS = {"spike": 3, "history": 3, "content": 4}


def multiply(g, rng, factor=5):
    """Multiply every metric in a random 14-day window with at least two posts."""
    g = g.sort_values("date").reset_index(drop=True)
    d = g.date
    spans = [(d >= s) & (d <= s + pd.Timedelta(days=SPIKE_DAYS)) for s in d]
    spans = [m for m in spans if m.sum() >= 2]
    if not spans:
        return None
    mask = spans[rng.integers(len(spans))]
    for m in METRICS:
        if m in g:
            g.loc[mask, m] = g.loc[mask, m] * factor
    return g


def delete_third(g, rng):
    """Delete a random contiguous block covering about one third of a creator's posts."""
    g = g.sort_values("date").reset_index(drop=True)
    if len(g) < 2:
        return None
    k = max(1, min(len(g) - 1, round(len(g) / 3)))
    s = int(rng.integers(0, len(g) - k + 1))
    return g.drop(range(s, s + k)).reset_index(drop=True)


def replace_last(g, donor, rng):
    """Donor's captions and results; target keeps its IDs and dates."""
    g = g.sort_values("date").reset_index(drop=True)
    donor = donor.sort_values("date").reset_index(drop=True)
    k = min(RECENT, len(g), len(donor))
    if k < 1:
        return None
    take = donor.sample(k, random_state=int(rng.integers(1e9))).sort_values("date")
    for c in ["caption"] + METRICS:
        if c in g and c in take:
            g.loc[g.index[-k:], c] = take[c].to_numpy()
    return g


def draw(df, creators, embed, rng, n=50):
    """Sample up to n creators, alter up to 10. Returns data and {user_id: kind}."""
    groups = {u: g for u, g in df.groupby("user_id")}
    pool = sorted(u for u in creators if u in groups)
    if not pool:
        return df.iloc[0:0].copy(), {}
    picked = list(rng.choice(pool, min(n, len(pool)), replace=False))
    eligible = picked
    altered = list(rng.choice(eligible, min(10, len(eligible)), replace=False)) if eligible else []
    centre = {}
    for u in picked:
        caps = [c for c in groups[u].caption.fillna("") if c.strip()] if "caption" in df else []
        if caps:
            v = embed(caps).mean(0)
            centre[u] = v / (np.linalg.norm(v) + 1e-9)
    kinds = [kind for kind, count in KINDS.items() for _ in range(count)]
    truth, out = {}, {u: groups[u] for u in picked}
    for i, u in enumerate(altered):
        kind = kinds[i % len(kinds)]
        if kind == "spike":
            new = multiply(groups[u], rng)
        elif kind == "history":
            new = delete_third(groups[u], rng)
        else:
            others = [d for d in centre if d != u]
            if u not in centre or not others:
                new = None
            else:  # donor from the least similar quarter = "unrelated"
                others.sort(key=lambda d: centre[u] @ centre[d])
                donors = others[: max(1, len(others) // 4)]
                new = replace_last(groups[u], groups[donors[rng.integers(len(donors))]], rng)
        if new is None:
            continue
        out[u], truth[u] = new, kind
    return pd.concat(out.values(), ignore_index=True), truth
