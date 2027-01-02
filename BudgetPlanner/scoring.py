"""Turn agent outputs into one candidate row per creator: eligibility and value per post."""
import numpy as np
import pandas as pd

from constraints import cost_per_post
from inputs import topic_distribution


def trend_alignment(data, as_of=None):
    """user_id -> alignment in [-1, 1]: the creator's recent topic mix weighted by predicted growth.
    predicted_growth is a ratio (1 = flat), as in (future+5)/(previous+5)."""
    trends, posts = data.get("trends"), data.get("post_topics")
    if trends is None or posts is None:
        return {}
    if (trends.predicted_growth <= 0).any() or trends.topic.duplicated().any():
        raise ValueError("Trend growth must be positive ratios, one row per topic")
    signal = dict(zip(trends.topic.astype(str), np.tanh(np.log(trends.predicted_growth.astype(float)))))
    posts = posts.assign(date=pd.to_datetime(posts.date, utc=True, format="mixed"))
    end = pd.to_datetime(as_of, utc=True) if as_of else posts.date.max() + pd.Timedelta(seconds=1)
    posts = posts[(posts.date < end) & (posts.date >= end - pd.Timedelta(days=90))]
    return {u: float(np.mean([signal.get(str(t), 0.0) for t in g.topic])) for u, g in posts.groupby("user_id")}


def find_conflict(r, intel_row, trend, use):
    """One agent is positive about the creator while Campaign Auditor has doubts."""
    if not use["auditor"]:
        return ""
    positive, doubts = [], []
    if trend > 0:
        positive.append(f"Trend Scout: their topics are growing (alignment {trend:+.2f})")
    usual = intel_row.get("usual_performance", np.nan)
    if use["intel"] and usual > 0 and r["predicted"] > usual:
        positive.append(f"Influencer Intel: next post predicted {r['predicted'] / usual - 1:+.0%} vs usual")
    if r["credibility"] in ("Needs review", "Highly suspicious"):
        doubts.append(f"Campaign Auditor: {r['credibility']}")
    if (r["avoid_risk"] or 0) >= 20:
        doubts.append(f"Campaign Auditor: avoid-topic risk {r['avoid_risk']:.0f}")
    return "; ".join(positive) + " BUT " + "; ".join(doubts) if positive and doubts else ""


def build_candidates(data, cfg, brief=None, as_of=None):
    """Turn creator and agent tables into candidate rows with eligibility and value."""
    use = cfg["use"]
    table = lambda name: ({} if data.get(name) is None else
                          data[name].set_index("user_id").to_dict("index"))
    intel, audit = table("intel"), table("auditor")
    align = trend_alignment(data, as_of) if use["trend"] else {}
    priorities = (brief or {}).get("topic_priorities") or {}
    rows = []
    for c in data["creators"].to_dict("records"):
        uid = c["user_id"]
        r = {"user_id": uid, "followers": c["followers"], "reasons": []}
        no = r["reasons"].append
        rows.append(r)
        if uid in cfg["exclude_creators"]:
            no("Excluded by the campaign manager")
        if pd.isna(c["followers"]):
            no("No follower count, so no price")
            continue
        r["cost_per_post"] = cost_per_post(float(c["followers"]), cfg["rate_card"])

        # performance estimate
        i = intel.get(uid, {})
        if use["intel"]:
            point, low, high = (i.get(k, np.nan) for k in
                                ("predicted_performance", "lower_estimate", "upper_estimate"))
            source = "Influencer Intel"
        else:  # no-AI baseline: usual result and the creator's own historical spread
            point, low, high = (c.get(k, np.nan) for k in ("usual", "usual_low", "usual_high"))
            if pd.isna(point):
                point = i.get("usual_performance", np.nan)
            source = "historical usual"
        if pd.isna([point, low, high]).any():
            no(f"No usable {source} estimate/range" + (f" ({i.get('status')})" if i.get("status") else ""))
            continue
        if not 0 <= low <= high or point < 0:
            no(f"Invalid {source} range: {low}, {point}, {high}")
            continue
        r.update(predicted=float(point), lower=float(low), upper=float(high), source=source)

        # campaign suitability
        a = audit.get(uid)
        if a is None:
            no("No Campaign Auditor result")
            continue
        fit, risk = a.get("content_fit_score"), a.get("avoid_topic_risk_score")
        assessment = a.get("anomaly_assessment")
        assessment = "Not enough data" if pd.isna(assessment) else assessment
        r.update(content_fit=None if pd.isna(fit) else float(fit),
                 avoid_risk=None if pd.isna(risk) else float(risk), credibility=assessment,
                 evidence=str(a.get("anomaly_evidence") or "").replace("nan", ""))
        # the content-fit rule defines the campaign's creator pool, so it applies to every strategy
        if pd.isna(fit):
            no("No content-fit score (no captions)")
        elif fit < cfg["min_content_fit"]:
            no(f"Content fit {fit:.0f} is below {cfg['min_content_fit']}")
        mult = 1.0
        if use["auditor"]:
            if pd.isna(risk):
                no("No avoid-topic result")
                continue
            if risk > cfg["max_avoid_risk"]:
                no(f"Avoid-topic risk {risk:.0f} exceeds {cfg['max_avoid_risk']}")
            if assessment in cfg["exclude_assessments"]:
                no(f"Anomaly assessment '{assessment}'. {r['evidence'][:200]}")
            if assessment not in cfg["credibility"]:
                raise ValueError(f"Unknown anomaly assessment '{assessment}'")
            fit_value = 0 if pd.isna(fit) else fit / 100
            mult = ((1 - cfg["fit_weight"] + cfg["fit_weight"] * fit_value)
                    * cfg["credibility"][assessment] * (1 - cfg["avoid_weight"] * risk / 100))
        r["trend_alignment"] = align.get(uid)
        trend = align.get(uid) or 0.0
        r["conflict"] = find_conflict(r, i, trend, use)
        if r["conflict"] and cfg["conflict_rule"] == "audit_wins":
            trend = min(trend, 0.0)  # no bonus for growth when the numbers or content are in doubt
        mult *= 1 + cfg["trend_weight"] * trend
        if priorities:  # manager's topic priorities: 1 = normal, 2 = twice as important
            dist = topic_distribution(a.get("topic_distribution"))
            boost = sum(share / 100 * (priorities.get(t, 1) - 1) for t, share in dist.items())
            mult *= 1 + cfg["priority_weight"] * float(np.clip(boost, -1, 1))
        cautious = r["predicted"] - cfg["risk_aversion"] * max(r["predicted"] - r["lower"], 0)
        r["value_per_post"] = cautious * mult
        r["multiplier"] = mult
    for r in rows:
        r["eligible"] = not r["reasons"]
    return rows