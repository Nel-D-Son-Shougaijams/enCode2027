"""All rules, weights and thresholds. Override with --config file.json or the brief's "constraints"."""
import copy
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("planner")

DEFAULTS = {
    "rate_card": [[0, 5000], [10000, 12000], [50000, 40000], [250000, 120000], [1000000, 300000]],
    "prices_simulated": True,   # set to False only if the rate card holds real quoted prices
    "budget": 1_000_000,
    "min_creators": 4,
    "large_followers": 1_000_000,
    "max_large": 2,
    "max_posts": 3,
    "max_creator_share": 0.35,
    "exclude_creators": [],
    "require_creators": [],
    # eligibility
    "min_content_fit": 30,
    "max_avoid_risk": 40,
    "exclude_assessments": ["Highly suspicious"],
    # objective (value = risk-adjusted views x multipliers); assumptions, not learned
    "diminishing": [1.0, 0.85, 0.70],
    "risk_aversion": 0.25,        # 0 = trust the point estimate, 1 = plan on the lower bound
    "fit_weight": 0.5,            # fit 0 keeps 50% of value, fit 100 keeps all
    "credibility": {"Normal": 1.0, "Needs review": 0.6, "Highly suspicious": 0.3,
                    "Not enough data": 0.8, "Not checked": 0.8},
    "avoid_weight": 0.5,          # value x (1 - weight * risk/100)
    "trend_weight": 0.2,          # at most +/-20%
    "priority_weight": 0.2,
    # when an agent is positive but the Auditor has doubts: "audit_wins" drops the trend boost,
    # "warn_only" keeps the scoring unchanged and just reports the disagreement
    "conflict_rule": "audit_wins",
    "use": {"intel": True, "trend": True, "auditor": True},
}


def load_config(path=None, brief=None, **overrides):
    """Merge DEFAULTS, an optional JSON config, brief constraints/budget and CLI overrides."""
    cfg = copy.deepcopy(DEFAULTS)
    sources = []
    if path:
        sources.append(json.loads(Path(path).read_text(encoding="utf-8")))
    if brief:
        extra = dict(brief.get("constraints") or {})
        if brief.get("budget") is not None:
            extra["budget"] = brief["budget"]
        sources.append(extra)
    sources.append({k: v for k, v in overrides.items() if v is not None})
    for src in sources:
        unknown = set(src) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown settings: {sorted(unknown)}")
        cfg.update(src)
    return cfg