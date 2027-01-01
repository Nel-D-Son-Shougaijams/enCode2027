# Evaluation report
NOT RUN on real data. `evaluate.py` overwrites this file.

## Method and our reading of the rules
- One common pool per date: 3+ posts in the previous 28 days, content fit >= 30, followers and estimate available.
- n bought posts = the creator's first n posts in the next 28 days; unpublished posts count zero, cost kept.
- "No AI" baseline: median of last 10 posts, range = their 10th-90th percentile (our definition).
- Removing the Auditor removes risk and credibility from scoring; the shared fit rule still applies.
- Robustness: 20% of the pool altered using posts before the date, models not retrained, their spend earns zero.
  Trend files are not altered.
