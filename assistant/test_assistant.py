"""Tests with fake Ollama replies and fake pipeline outputs. Run: python assistant/test_assistant.py"""
import json, tempfile
from pathlib import Path
import app, llm

S = {"required": ["a"]}
def fake(fail_gpu=False, content='{"a":1}', vram=0):
    """Return a fake Ollama call function with configurable failure, content and VRAM share."""
    def call(path, body=None):
        """Simulate the Ollama endpoints used by Ollama.json."""
        if path == "/api/ps":
            return {"models": [{"name": "qwen3:8b", "size": 10, "size_vram": vram}]}
        if fail_gpu and "num_gpu" not in body["options"]:
            raise llm.LLMError("out of memory")
        return {"message": {"content": content}}
    return call
def client(mode, **kw):
    """Build an Ollama client whose _call is replaced by a fake response function."""
    c = llm.Ollama(mode=mode); c._call = fake(**kw); return c

c = client("cpu"); assert c.json("", "", S) == {"a": 1} and c.status["using"] == "CPU"
c = client("auto", fail_gpu=True); c.json("", "", S); assert "fell back" in c.status["reason"]
c = client("npu"); c.json("", "", S); assert "not supported" in c.status["reason"] and c.status["using"] == "CPU"
c = client("gpu"); c.json("", "", S); assert c.status["using"] == "CPU"  # never claims a GPU it did not use
for bad in ["nonsense", "[]", "{}"]:
    try: client("cpu", content=bad).json("", "", S); raise AssertionError(bad)
    except llm.LLMError: pass
try: llm.Ollama(host="http://127.0.0.1:1", timeout=2).json("", "", S); raise AssertionError
except llm.LLMError: pass
assert app.parse_budget("we have ₹10,00,000") == 1e6 and app.parse_budget("Cut the budget to 6 lakh") == 6e5
assert app.parse_budget("for 18 year olds with 10k followers") is None
with tempfile.TemporaryDirectory() as d:
    app.PRIVATE = Path(d) / "private"
    out = app.PRIVATE / "posts.csv"
    app.anonymise("user_id,username,caption,followers,extra\n77,realname,hi @pal from realname,500,dropme\n", out)
    text = out.read_text()
    assert "realname" not in text and "@pal" not in text
    assert "username" not in text and "extra" not in text and "dropme" not in text
    assert "followers" not in text and "500" in (out.parent / "creators.csv").read_text()
    try: app.find_handoffs(Path(d)); raise AssertionError
    except ValueError: pass
print("PASS")
