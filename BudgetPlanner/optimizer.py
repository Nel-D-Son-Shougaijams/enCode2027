"""Mixed-integer linear program (SciPy/HiGHS). Independent of the rest of the platform.

x[i,k] = 1 if creator i's k-th post is bought. Maximise sum(value_i * diminishing_k * x[i,k]).
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


class Infeasible(ValueError):
    """Raised when no plan can satisfy the active constraints."""
    pass


def optimize(cands, cfg):
    """cands: dicts with user_id, followers, cost_per_post, value_per_post. Returns {user_id: posts}."""
    cands = sorted(cands, key=lambda r: r["user_id"])
    required = set(cfg["require_creators"])
    missing = required - {r["user_id"] for r in cands}
    if missing:
        raise Infeasible(f"Required creators are not eligible: {sorted(missing)}")
    cap = cfg["max_creator_share"] * cfg["budget"]
    usable = [r for r in cands if r["cost_per_post"] <= min(cap, cfg["budget"])]
    if required - {r["user_id"] for r in usable}:
        raise Infeasible("A required creator costs more than the per-creator cap")
    if len(usable) < cfg["min_creators"]:
        raise Infeasible(f"Only {len(usable)} eligible creators are affordable under the cap; "
                         f"need {cfg['min_creators']}")
    if not usable:
        return {}
    K, n = cfg["max_posts"], len(usable)
    cost = np.array([r["cost_per_post"] for r in usable], float)
    value = np.array([r["value_per_post"] * cfg["diminishing"][k] for r in usable for k in range(K)])
    # tiny cost penalty: between equal plans, spend less
    objective = -value / max(value.max(), 1) + 1e-9 * np.repeat(cost, K) / cfg["budget"]
    rows, lo, hi = [], [], []

    def add(row, low, high):
        """Add one linear constraint row with lower and upper bounds."""
        rows.append(row)
        lo.append(low)
        hi.append(high)

    add(np.repeat(cost, K) / cfg["budget"], -np.inf, 1.0)
    first = np.zeros(n * K)
    first[::K] = 1
    add(first, cfg["min_creators"], np.inf)
    large = np.zeros(n * K)
    large[::K] = [r["followers"] >= cfg["large_followers"] for r in usable]
    add(large, -np.inf, cfg["max_large"])
    for i, r in enumerate(usable):
        spend = np.zeros(n * K)
        spend[i * K:(i + 1) * K] = cost[i] / cfg["budget"]
        add(spend, -np.inf, cfg["max_creator_share"])
        for k in range(1, K):  # post k needs post k-1
            order = np.zeros(n * K)
            order[i * K + k], order[i * K + k - 1] = 1, -1
            add(order, -np.inf, 0)
    lower = np.zeros(n * K)
    for i, r in enumerate(usable):
        if r["user_id"] in required:
            lower[i * K] = 1
    res = milp(objective, integrality=np.ones(n * K), bounds=Bounds(lower, 1),
               constraints=LinearConstraint(np.array(rows), lo, hi),
               options={"time_limit": 60, "mip_rel_gap": 0})
    if res.status == 2:
        raise Infeasible("No plan satisfies all constraints (budget too small for the minimum creators?)")
    if res.status != 0:
        raise RuntimeError(f"Solver did not prove optimality: {res.message}")
    x = np.round(res.x).reshape(n, K).astype(int)
    return {r["user_id"]: int(x[i].sum()) for i, r in enumerate(usable) if x[i].sum()}
