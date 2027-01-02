"""Explanations built only from computed values and agent outputs."""
from optimizer import Infeasible, optimize


def value_of(alloc, cands, cfg):
    """Return total value of an allocation using per-post values and diminishing returns."""
    by = {r["user_id"]: r for r in cands}
    return sum(by[u]["value_per_post"] * sum(cfg["diminishing"][:n]) for u, n in alloc.items())


def why_selected(r, posts, cfg):
    """Return a human-readable reason for a creator's selection and post count."""
    text = (f"Predicted {r['predicted']:,.0f} per post ({r['source']}; range {r['lower']:,.0f}-{r['upper']:,.0f}) "
            f"at ₹{r['cost_per_post']:,.0f}{' (simulated price)' if cfg['prices_simulated'] else ''}; {1000 * r['value_per_post'] / r['cost_per_post']:,.1f} value per "
            f"₹1,000. Content fit {r.get('content_fit')}, credibility '{r.get('credibility')}'.")
    if r.get("trend_alignment") is not None:
        text += f" Trend alignment {r['trend_alignment']:+.2f}."
    if posts >= cfg["max_posts"]:
        limit = "the post limit"
    elif (posts + 1) * r["cost_per_post"] > cfg["max_creator_share"] * cfg["budget"]:
        limit = "the per-creator spending cap"
    else:
        limit = "a better use of the remaining budget elsewhere (or not enough budget left)"
    return text + f" {posts} post(s): more was stopped by {limit}."


def what_could_be_wrong(r, posts, cfg):
    """Weak points of one pick, built only from the planner's own inputs and settings."""
    out = []
    low = 1 - r["lower"] / r["predicted"] if r["predicted"] > 0 else 0
    out.append(f"Each post could reach only {r['lower']:,.0f} views, {low:.0%} below the prediction.")
    if r.get("credibility") in ("Needs review", "Highly suspicious"):
        out.append(f"Their past numbers may not be reliable ({r['credibility']}). {r.get('evidence', '')[:200]}")
    elif r.get("credibility") == "Not enough data":
        out.append("There was not enough history to check their numbers.")
    elif r.get("credibility") == "Not checked":
        out.append("Campaign Auditor's anomaly checks were not run, so their numbers were not checked for unusual patterns.")
    if (r.get("avoid_risk") or 0) > 0:
        out.append(f"Some posts may touch topics to avoid (risk {r['avoid_risk']:.0f}). Read them first.")
    if r.get("content_fit") is not None and r["content_fit"] < 60:
        out.append(f"Their content fit is only {r['content_fit']:.0f} out of 100.")
    trend = r.get("trend_alignment")
    if trend is None:
        out.append("No trend information was available for them.")
    elif trend > 0:
        out.append("The growth forecast for their topics may not happen.")
    elif trend < 0:
        out.append("Their topics are forecast to decline.")
    if posts > 1:
        out.append("Repeat posts may perform worse than the assumed discount.")
    return out


def settlement(r, posts, cfg):
    """How a disagreement between agents was handled."""
    bought = f"{posts} post(s) bought" if posts else "not bought"
    if not r["eligible"]:
        return f"Creator is ineligible ({'; '.join(r['reasons'])[:200]}), so {bought}."
    if cfg["conflict_rule"] == "audit_wins":
        return (f"Campaign Auditor's doubts won: any trend bonus was removed and the usual "
                f"penalties apply; {bought}.")
    return f"Reported only; scoring unchanged; {bought}."


def why_not(uid, alloc, cands, eligible, cfg):
    """Force the creator in, re-optimise, and report what that costs."""
    r = next((c for c in cands if c["user_id"] == uid), None)
    if r is None:
        return f"{uid} is not in the creator list."
    if not r["eligible"]:
        return f"{uid} is ineligible: " + "; ".join(r["reasons"])
    if uid in alloc:
        return f"{uid} is already in the plan with {alloc[uid]} post(s)."
    try:
        forced = optimize(eligible, {**cfg, "require_creators": [*cfg["require_creators"], uid]})
    except Infeasible as e:
        return f"{uid} cannot be added: {e}"
    loss = value_of(alloc, cands, cfg) - value_of(forced, cands, cfg)
    dropped = sorted(set(alloc) - set(forced))
    return (f"Forcing {uid} in would lower plan value by {loss:,.0f}"
            + (f" and drop {', '.join(dropped)}." if dropped else " by moving posts around."))


def constraint_effects(alloc, eligible, cands, cfg):
    """How much value would each rule's removal add? These are what-ifs, not permission to break rules."""
    base = value_of(alloc, cands, cfg)
    n = len(cfg["diminishing"])
    tests = {"10% more budget": {"budget": cfg["budget"] * 1.1,
                                 "max_creator_share": cfg["max_creator_share"] / 1.1},
             "no minimum creator count": {"min_creators": 0},
             "no limit on 1M+ creators": {"max_large": len(eligible)},
             "no 35%-style creator cap": {"max_creator_share": 1.0},
             f"up to {n} posts instead of {cfg['max_posts']}": {"max_posts": n}}
    out = []
    for name, change in tests.items():
        try:
            gain = value_of(optimize(eligible, {**cfg, **change}), cands, {**cfg, **change}) - base
        except Infeasible:
            continue
        if gain > 1e-6:
            out.append({"change": name, "value_gain_pct": round(100 * gain / max(base, 1), 2)})
    return sorted(out, key=lambda x: -x["value_gain_pct"])