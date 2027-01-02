"""Competition rules: cost, input validation and independent checking of a finished plan."""
import math


def cost_per_post(followers, rate_card):
    """Return the rate-card price for a follower count, validating the count."""
    if followers is None or not math.isfinite(followers) or followers < 0:
        raise ValueError(f"Invalid follower count: {followers}")
    return [price for floor, price in rate_card if followers >= floor][-1]


def validate_config(c):
    """Validate planner settings and raise ValueError for impossible values or conflicts."""
    if not (c["budget"] > 0 and math.isfinite(c["budget"])):
        raise ValueError("Budget must be a positive number")
    if c["min_creators"] < 0 or c["max_posts"] < 1 or c["max_large"] < 0:
        raise ValueError("Creator and post limits must not be negative")
    if not 0 < c["max_creator_share"] <= 1:
        raise ValueError("max_creator_share must be between 0 and 1")
    if c["conflict_rule"] not in ("audit_wins", "warn_only"):
        raise ValueError("conflict_rule must be audit_wins or warn_only")
    if len(c["diminishing"]) < c["max_posts"]:
        raise ValueError("Give one diminishing factor per allowed post")
    if any(b > a for a, b in zip(c["diminishing"], c["diminishing"][1:])):
        raise ValueError("Diminishing factors must not increase")
    both = set(c["exclude_creators"]) & set(c["require_creators"])
    if both:
        raise ValueError(f"Creators both required and excluded: {sorted(both)}")


def check_plan(picks, c):
    """picks: list of dicts with posts, cost_per_post, followers, user_id."""
    spend = [p["posts"] * p["cost_per_post"] for p in picks]
    ids = {p["user_id"] for p in picks}
    return {
        "within_budget": sum(spend) <= c["budget"],
        "min_creators": len(picks) >= c["min_creators"],
        "max_large_creators": sum(p["followers"] >= c["large_followers"] for p in picks) <= c["max_large"],
        "posts_per_creator": all(1 <= p["posts"] <= c["max_posts"] for p in picks),
        "creator_share": all(s <= c["max_creator_share"] * c["budget"] + 1e-6 for s in spend),
        "unique_creators": len(ids) == len(picks),
        "required_included": set(c["require_creators"]) <= ids,
        "excluded_absent": not set(c["exclude_creators"]) & ids,
    }