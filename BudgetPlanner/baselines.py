"""Comparison strategies."""
from constraints import cost_per_post


def most_followed(pool, cfg):
    """One post each down the follower ranking, then further rounds up to the post limit."""
    ranked = sorted(pool, key=lambda r: (-r["followers"], r["user_id"]))
    alloc, spent, large = {}, 0.0, 0
    for _ in range(cfg["max_posts"]):
        for r in ranked:
            u, c = r["user_id"], cost_per_post(r["followers"], cfg["rate_card"])
            is_large = r["followers"] >= cfg["large_followers"]
            if (spent + c > cfg["budget"]
                    or (alloc.get(u, 0) + 1) * c > cfg["max_creator_share"] * cfg["budget"]
                    or (u not in alloc and is_large and large >= cfg["max_large"])):
                continue
            large += u not in alloc and is_large
            alloc[u] = alloc.get(u, 0) + 1
            spent += c
    return alloc
