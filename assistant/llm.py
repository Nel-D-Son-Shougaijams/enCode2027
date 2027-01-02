"""Ollama client and hardware selection. Standard library only."""
import json, logging, shutil, subprocess, urllib.request

log = logging.getLogger("llm")


class LLMError(RuntimeError):
    """Raised when Ollama cannot answer or returns malformed content."""
    pass


class Ollama:
    """Minimal Ollama chat client with CPU/GPU fallback and status reporting."""
    def __init__(self, host="http://127.0.0.1:11434", model="qwen3:1.7b", mode="auto", timeout=600):
        """Store host, model, mode and timeout settings and initialise status."""
        self.host, self.model, self.mode, self.timeout = host.rstrip("/"), model, mode, timeout
        self.status = {"requested": mode, "using": "not run yet", "reason": "", "model": model}

    def _call(self, path, body=None):
        """Call an Ollama API path with optional JSON and decode the response."""
        req = urllib.request.Request(self.host + path, json.dumps(body).encode() if body is not None else None,
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except (OSError, ValueError) as e:
            detail = e.read().decode(errors="ignore")[:200] if hasattr(e, "read") else str(e)
            raise LLMError(f"Ollama request failed: {detail}")

    def _report(self, note):
        """Report what Ollama actually loaded, not what hardware merely exists."""
        try:
            m = next(m for m in self._call("/api/ps")["models"] if m["name"].startswith(self.model))
            share = m.get("size_vram", 0) / max(m.get("size", 1), 1)
            using = "CPU" if share == 0 else "GPU" if share > 0.99 else f"CPU + GPU ({share:.0%} on GPU)"
        except (LLMError, KeyError, StopIteration):
            using = "unknown (Ollama did not report it)"
        gpu = "NVIDIA tool found" if shutil.which("nvidia-smi") else "no NVIDIA tool found on this computer"
        self.status.update(using=using, reason=note, gpu_hint=gpu)

    def json(self, system, user, schema):
        """Return a dict that has every key in schema['required']."""
        note = ""
        if self.mode == "npu":
            note = "NPU is not supported by this Ollama backend; used CPU."
        attempts = [{"num_gpu": 0}] if self.mode in ("cpu", "npu") else [{}, {"num_gpu": 0}]
        for n, hw in enumerate(attempts):
            body = {"model": self.model, "stream": False, "format": schema, "think": False,
                    "options": {"temperature": 0, "num_ctx": 4096, **hw},
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            try:
                reply = self._call("/api/chat", body)
                break
            except LLMError as e:
                if n == len(attempts) - 1:
                    raise
                note = f"Default (GPU) start failed, fell back to CPU: {e}"
                log.warning(note)
        if self.mode == "gpu" and not note:
            note = "GPU requested; see 'using' for what really happened."
        self._report(note)
        try:
            data = json.loads(reply["message"]["content"])
            assert isinstance(data, dict) and all(k in data for k in schema["required"])
        except (KeyError, ValueError, AssertionError):
            raise LLMError("The model returned a malformed answer. Please rephrase and try again.")
        return data

    def unload(self):
        """Free memory before the ML agents run."""
        try:
            self._call("/api/generate", {"model": self.model, "keep_alive": 0})
        except LLMError:
            pass
