"""Main pipeline: load -> score -> optimise -> validate -> explain -> save.

    python planner.py --brief data/example/brief.json --data-dir data/example --out data/predictions/base
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from config import load_config, log
from constraints import check_plan, validate_config
from explain import constraint_effects, settlement, what_could_be_wrong, why_not, why_selected
from inputs import load_inputs
from optimizer import Infeasible, optimize
from scoring import build_candidates


def make_plan(data, cfg, brief=None, as_of=None):
    """Build candidates, optimise eligible creators, validate and assemble the plan."""
    validate_config(cfg)
    cands = build_candidates(data, cfg, brief, as_of)
    eligible = [r for r in cands if r["eligible"]]
    alloc = optimize(eligible, cfg)
    picks = []
    for r in eligible:
        posts = alloc.get(r["user_id"], 0)
        if not posts:
            continue
        factor = sum(cfg["diminishing"][:posts])
        picks.append({"user_id": r["user_id"], "followers": int(r["followers"]),
                      "posts": posts, "cost_per_post": r["cost_per_post"],
                      "price_type": "SIMULATED" if cfg["prices_simulated"] else "quoted",
                      "allocation": posts * r["cost_per_post"],
                      "predicted_performance": round(r["predicted"] * factor),
                      "lower_estimate": round(r["lower"] * factor), "upper_estimate": round(r["upper"] * factor),
                      "content_fit_score": r.get("content_fit"), "credibility": r.get("credibility"),
                      "trend_alignment": r.get("trend_alignment"),
                      "uncertainty": round((r["upper"] - r["lower"]) / max(r["predicted"], 1), 2),
                      "rationale": why_selected(r, posts, cfg),
                      "what_could_prove_it_wrong": what_could_be_wrong(r, posts, cfg)})
    picks.sort(key=lambda p: -p["allocation"])
    checks = check_plan(picks, cfg)
    if not all(checks.values()):
        raise RuntimeError(f"Plan failed validation: {checks}")
    total = lambda k: sum(p[k] for p in picks)
    rejected = [{"user_id": r["user_id"], "eligible": r["eligible"],
                 "reason": "; ".join(r["reasons"]) or
                 f"Eligible but not chosen: {1000 * r['value_per_post'] / r['cost_per_post']:,.1f} value per "
                 "₹1,000 did not fit the best combination"}
                for r in cands if r["user_id"] not in alloc]
    price_note = ("Creator prices are SIMULATED from a follower-based rate card, not real quotes. "
                  "Spend figures depend on them." if cfg["prices_simulated"] else "Prices are quoted prices.")
    plan = {"price_note": price_note, "total_budget": cfg["budget"], "allocated": total("allocation"),
            "remaining": cfg["budget"] - total("allocation"), "selected_creators": len(picks),
            "total_posts": total("posts"), "expected_performance": total("predicted_performance"),
            "all_low_scenario": total("lower_estimate"), "all_high_scenario": total("upper_estimate"),
            "range_note": "Sums of per-post bounds. NOT an 80% range for the campaign total.",
            "constraint_checks": checks, "high_uncertainty": [p["user_id"] for p in picks if p["uncertainty"] > 1],
            "creators": picks, "rejected": rejected, "settings": cfg,
            "agent_disagreements": [{"user_id": r["user_id"], "conflict": r["conflict"],
                                     "how_settled": settlement(r, alloc.get(r["user_id"], 0), cfg)}
                                    for r in cands if r.get("conflict")],
            "plan_level_risks": [
                *([price_note] if cfg["prices_simulated"] else []),
                *(["Campaign Auditor's anomaly model was not trained; anomaly checks were skipped."]
                  if any(p.get("credibility") == "Not checked" for p in picks) else []),
                "One predicted value is reused for every post in the plan.",
                "The low and high totals are not an 80% range for the whole campaign."]}
    return plan, cands, eligible, alloc


def save(plan, out):
    """Save plan JSON, CSV and rejected list without overwriting an existing plan."""
    out = Path(out)
    if (out / "plan.json").exists():
        raise SystemExit(f"{out} already has a plan. Use a new --out so the original is kept.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    pd.DataFrame(plan["creators"]).to_csv(out / "plan.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(plan["rejected"]).to_csv(out / "rejected.csv", index=False, encoding="utf-8-sig")


def compare(old, new):
    """Compare two plans by changed post counts, spend and expected performance."""
    a = {p["user_id"]: p["posts"] for p in old["creators"]}
    b = {p["user_id"]: p["posts"] for p in new["creators"]}
    changes = {u: [a.get(u, 0), b.get(u, 0)] for u in sorted(set(a) | set(b)) if a.get(u, 0) != b.get(u, 0)}
    return {"posts_changed_old_new": changes,
            "allocated": [old["allocated"], new["allocated"]],
            "expected_performance": [old["expected_performance"], new["expected_performance"]]}


def main():
    """CLI entry point: load inputs, optimise, optionally explain/compare and save."""
    p = argparse.ArgumentParser()
    p.add_argument("--brief", required=True)
    p.add_argument("--data-dir", help="folder with creators.csv, intel.csv, auditor.csv, trends.csv, post_topics.csv")
    for name in ["creators", "intel", "auditor", "trends", "post-topics"]:
        p.add_argument(f"--{name}")
    p.add_argument("--out", default="data/predictions/plan")
    p.add_argument("--config")
    p.add_argument("--budget", type=float)
    p.add_argument("--min-creators", type=int)
    p.add_argument("--max-posts", type=int)
    p.add_argument("--exclude", nargs="*")
    p.add_argument("--require", nargs="*")
    p.add_argument("--compare", help="an earlier plan.json")
    p.add_argument("--why-not", help="creator id")
    a = p.parse_args()

    def path(name, attr):
        """Resolve an agent CSV path from an explicit flag or the --data-dir folder."""
        given = getattr(a, attr)
        if given:
            return given
        f = Path(a.data_dir or ".") / f"{name}.csv"
        return str(f) if a.data_dir and f.exists() else None

    try:
        brief = json.loads(Path(a.brief).read_text(encoding="utf-8"))
        cfg = load_config(a.config, brief, budget=a.budget, min_creators=a.min_creators,
                          max_posts=a.max_posts, exclude_creators=a.exclude, require_creators=a.require)
        files = {k: path(k, k) for k in ["creators", "intel", "auditor", "trends", "post_topics"]}
        if not files["intel"] or not files["auditor"]:
            raise ValueError("Influencer Intel and Campaign Auditor files are both required")
        if not (files["trends"] and files["post_topics"]):
            log.warning("No Trend Scout data: planning WITHOUT trend alignment")
            cfg["use"]["trend"] = False
        plan, cands, eligible, alloc = make_plan(load_inputs(**files), cfg, brief)
        plan["trend_scout_used"] = cfg["use"]["trend"]
        plan["possible_improvements"] = constraint_effects(alloc, eligible, cands, cfg)
        if a.why_not:
            print(why_not(a.why_not, alloc, cands, eligible, cfg))
        if a.compare:
            plan["comparison"] = compare(json.loads(Path(a.compare).read_text(encoding="utf-8")), plan)
            print(json.dumps(plan["comparison"], indent=2))
    except (Infeasible, ValueError) as e:
        raise SystemExit(f"Cannot plan: {e}")
    save(plan, a.out)
    log.info("%d creators, %d posts, ₹%s of ₹%s -> %s", plan["selected_creators"], plan["total_posts"],
             f"{plan['allocated']:,.0f}", f"{plan['total_budget']:,.0f}", a.out)


if __name__ == "__main__":
    main()
