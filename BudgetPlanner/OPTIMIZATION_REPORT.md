# Optimization
**Method:** MILP (SciPy HiGHS). Binary x[i,k] = creator i's k-th post is bought; post k requires post k-1.
Maximise the sum of value_i x d_k x x[i,k], with budget, minimum creators, 1M+ limit, posts and spend caps.

**Value per post** (unit: adjusted views):

    cautious = predicted - 0.25 x (predicted - lower)
    value = cautious x (0.5 + 0.5 x fit/100) x credibility x (1 - 0.5 x avoid_risk/100) x (1 + 0.2 x trend)

| Setting | Default | Effect of raising it |
|---|---|---|
| risk_aversion | 0.25 | prefers predictable creators |
| fit_weight | 0.5 | fit matters more than reach |
| avoid_weight | 0.5 | penalises avoid-topic matches more |
| trend_weight | 0.2 | trends can change value by up to this fraction |
| credibility | Normal 1, Needs review 0.6, Not enough data 0.8 | |
| diminishing | 1, 0.85, 0.70 | assumption: no data on repeat posts |

**Eligibility:** fit >= 30, avoid risk <= 40, not "Highly suspicious". All configurable.

**Trend:** mean over the creator's last 90 days of posts of tanh(ln(predicted_growth)). Influencer Intel does not
use trends, so this is not counted twice. Content fit and avoid risk both come from captions but measure different lists.

**Budget efficiency** follows from maximising value under a fixed budget; there is no separate weight.
**Uncertainty:** the bounds are per post. Their sums are all-low/all-high scenarios, not a campaign 80% range.
One prediction is reused for every post in the 28 days.
**Alternatives:** raw predicted views alone ignores suitability; adding scores to views mixes units.
These weights are judgement calls, not learned or validated.
**Target audience and free-text objectives are not scored.** Use `topic_priorities` in the brief.
