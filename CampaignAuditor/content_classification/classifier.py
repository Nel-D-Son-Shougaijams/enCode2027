"""Score creators against a campaign brief. No training happens here."""
import numpy as np
import pandas as pd

from stance import check_stance


def read_topics(items):
    """Accept "Gaming" or {"name": "Gaming", "description": "video games, esports"}."""
    out = []
    for t in items or []:
        if isinstance(t, str) and t.strip():
            out.append((t.strip(), t.strip()))
        elif isinstance(t, dict) and t.get("name"):
            out.append((t["name"], f"{t['name']}: {t.get('description', '')}".strip(": ")))
    return out


def parse_brief(brief):
    """Extract desired topics, query texts and avoided topics from a campaign brief."""
    desired = read_topics(brief.get("desired_topics"))
    queries = desired + read_topics(brief.get("desired_keywords"))
    description = (brief.get("campaign_description") or "").strip()
    if description:
        queries.append(("campaign description", description))
    if not queries:
        raise ValueError("Brief needs desired_topics, desired_keywords or campaign_description")
    return desired, queries, read_topics(brief.get("avoid_topics"))


def post_similarities(df, brief, embedder):
    """One row per captioned post: cosine similarity to the brief (vectors are unit length)."""
    desired, queries, avoid = parse_brief(brief)
    posts = df[df.caption_clean.str.strip() != ""].copy()
    if posts.empty:
        return posts, desired
    P = embedder.encode(posts.caption_clean.tolist())
    Q = embedder.encode([text for _, text in queries])
    sims = P @ Q.T
    posts["fit_sim"] = sims.max(axis=1)
    for i, (name, _) in enumerate(desired):
        posts[f"topic::{name}"] = sims[:, i]
    posts["avoid_sim"], posts["avoid_topic"] = -1.0, ""
    if avoid:
        A = P @ embedder.encode([text for _, text in avoid]).T
        posts["avoid_sim"] = A.max(axis=1)
        posts["avoid_topic"] = [avoid[j][0] for j in A.argmax(axis=1)]
    posts["stance"] = ""
    return posts, desired


def recency_weights(dates, as_of, half_life, floor):
    """Return exponential recency weights with a minimum floor."""
    age = np.maximum((as_of - dates).dt.total_seconds().to_numpy() / 86400, 0)
    return np.maximum(0.5 ** (age / half_life), floor)


def score_creator(g, desired, s, as_of):
    """Compute fit, consistency, avoid risk and evidence for one creator's captioned posts."""
    g = g.sort_values(["date", "post_id"])
    w = recency_weights(g.date, as_of, s["half_life_days"], s["min_weight"])
    sim = g.fit_sim.to_numpy()
    relevant = sim >= s["relevant_threshold"]
    strength = np.clip((sim - (s["relevant_threshold"] - 0.1)) / 0.3, 0, 1)
    fit = 100 * (0.6 * np.average(relevant, weights=w) + 0.4 * np.average(strength, weights=w))

    size = s["chunk_size"]
    n_chunks = max(len(g) // size, 1)
    chunks = np.array_split(relevant, n_chunks)
    consistency = 100 * np.mean([min(c.mean() / s["chunk_target"], 1) for c in chunks])

    matched_avoid = g.avoid_sim.to_numpy() >= s["avoid_threshold"]
    cleared = matched_avoid & (g.stance.to_numpy() == "warning")
    hit = matched_avoid & ~cleared  # warnings against the topic do not count as risk
    share = np.average(hit, weights=w)
    n_hit = int(hit.sum())
    # n/(n+1) softens the effect of one possibly ambiguous post
    risk = 100 * min(share / s["avoid_saturation"], 1) * (n_hit / (n_hit + 1)) if n_hit else 0.0

    distribution, matched = {}, []
    if desired:
        T = g[[f"topic::{n}" for n, _ in desired]].to_numpy()
        for i, (name, _) in enumerate(desired):
            mine = (T.argmax(axis=1) == i) & (T.max(axis=1) >= s["relevant_threshold"])
            distribution[name] = round(float(mine.mean()) * 100, 1)
            if mine.sum() >= 2 and mine.mean() >= 0.1:
                matched.append(name)

    evidence = [f"{int(relevant.sum())} of {len(g)} captioned posts are similar enough to the campaign."]
    for r in g[relevant].nlargest(3, "fit_sim").itertuples():
        evidence.append(f"Relevant ({r.fit_sim:.2f}, {r.date.date()}, {r.post_id}): {r.caption_clean[:140]}")
    for r in g[hit].nlargest(5, "avoid_sim").itertuples():
        evidence.append(f"Check: may involve {r.avoid_topic} ({r.avoid_sim:.2f}, stance: {r.stance}, "
                        f"{r.date.date()}, {r.post_id}): {r.caption_clean[:140]}")
    for r in g[cleared].nlargest(5, "avoid_sim").itertuples():
        evidence.append(f"Not counted: seems to warn against {r.avoid_topic} ({r.date.date()}, "
                        f"{r.post_id}): {r.caption_clean[:140]}")

    if len(g) < s["min_posts"]:
        assessment = "Insufficient data"
    elif risk >= 50 and n_hit >= 2:
        assessment = "High avoid-topic risk - review"
    else:
        assessment = ("Good campaign fit" if fit >= 60 else "Partial fit" if fit >= 30 else "Weak fit")
        if n_hit:
            assessment += " - check flagged posts"
    return {"content_fit_score": round(float(fit)), "avoid_topic_risk_score": round(float(risk)),
            "content_consistency_score": round(float(consistency)),
            "mean_similarity": round(float(sim.mean()), 3), "median_similarity": round(float(np.median(sim)), 3),
            "relevant_post_pct": round(float(relevant.mean()) * 100, 1),
            "topic_distribution": distribution, "matched_topics": matched,
            "max_avoid_similarity": round(float(g.avoid_sim.max()), 3) if (g.avoid_sim > -1).any() else None,
            "cleared_by_stance_count": int(cleared.sum()),
            "avoid_post_count": n_hit, "avoid_post_pct": round(float(hit.mean()) * 100, 1),
            "potential_avoid_topics": sorted(set(g.avoid_topic[hit])), "evidence": evidence,
            "assessment": assessment}


def classify(df, brief, embedder, settings, as_of=None):
    """Score every creator in a cleaned frame against the brief, including empty-caption cases."""
    as_of = pd.to_datetime(as_of, utc=True) if as_of else df.date.max()
    df = df[df.date <= as_of]
    posts, desired = post_similarities(df, brief, embedder)
    if len(posts):
        flagged = posts.avoid_sim >= settings["avoid_threshold"]
        if flagged.any():
            posts.loc[flagged, "stance"] = check_stance(posts.caption_clean[flagged].tolist(),
                                                        posts.avoid_topic[flagged].tolist())
    groups = dict(tuple(posts.groupby("user_id"))) if len(posts) else {}
    results = []
    for uid, all_posts in df.groupby("user_id"):
        base = {"user_id": uid, "total_posts": len(all_posts),
                "captioned_posts": len(groups.get(uid, []))}
        if uid in groups:
            base.update(score_creator(groups[uid], desired, settings, as_of))
        else:
            base.update(content_fit_score=None, avoid_topic_risk_score=None, content_consistency_score=None,
                        evidence=["No captions."], assessment="Insufficient data")
        results.append(base)
    results.sort(key=lambda r: (r["content_fit_score"] is None, -(r["content_fit_score"] or 0),
                                r["avoid_topic_risk_score"] or 0))
    return results