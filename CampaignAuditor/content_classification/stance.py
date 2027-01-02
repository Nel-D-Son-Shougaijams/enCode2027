"""Second look at flagged posts: is the creator promoting the avoided topic, or warning against it?
Runs a small local model on the CPU, only on posts that already matched an avoided topic."""
from config import log

MODEL = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"  # small, English
MIN_CONFIDENCE = 0.70                  # below this the post stays flagged
SKIP_TOPICS = ("politic", "adult")     # criticising or warning is still risky content here

LABELS = {"warning": "warns people against or criticises",
          "promoting": "promotes or encourages",
          "mention": "only mentions, without a clear opinion on,"}

_pipe = None


def _model():
    """Load and cache the zero-shot stance classifier."""
    global _pipe
    if _pipe is None:
        from transformers import pipeline
        _pipe = pipeline("zero-shot-classification", model=MODEL, device=-1)
    return _pipe


def judge(caption, topic):
    """Return (label, confidence)."""
    names = {f"{text} {topic.lower()}": key for key, text in LABELS.items()}
    out = _model()(caption, list(names), hypothesis_template="This post {}.", multi_label=False)
    return names[out["labels"][0]], float(out["scores"][0])


def check_stance(captions, topics):
    """One result per post: 'warning', 'promoting', 'mention', 'unsure', 'skipped' or 'unchecked'."""
    results = []
    try:
        for caption, topic in zip(captions, topics):
            if any(word in topic.lower() for word in SKIP_TOPICS):
                results.append("skipped")
                continue
            label, confidence = judge(caption, topic)
            results.append(label if confidence >= MIN_CONFIDENCE else "unsure")
    except Exception as e:  # never silently clear a post
        log.warning("Stance check unavailable (%s). All matches stay flagged.", e)
        results = ["unchecked"] * len(captions)
    return results