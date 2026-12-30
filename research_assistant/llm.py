"""The local language model, behind one small interface.

The app talks to Ollama on this computer only (http://127.0.0.1:11434 by
default). A host that is not this computer is refused, so Library text never
leaves the laptop. Tests use a stand-in model; real answer quality and speed
can only be checked on Rabia's laptop with Ollama installed.
"""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class LLMUnavailable(RuntimeError):
    """The model could not be reached or could not answer. The message says why in plain words."""


class LLM(Protocol):
    name: str

    def generate(self, system: str, prompt: str) -> str: ...


@dataclass
class OllamaLLM:
    model: str = "qwen2.5:3b"
    host: str = "http://127.0.0.1:11434"
    timeout_seconds: float = 180.0
    temperature: float = 0.0
    context_tokens: int = 4096

    def __post_init__(self) -> None:
        parsed = urlparse(self.host)
        if parsed.scheme != "http" or (parsed.hostname or "") not in LOCAL_HOSTS:
            raise ValueError(f"Ollama host must be on this computer (http://127.0.0.1:11434), not {self.host!r}. "
                             "Library text must not leave the laptop.")

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def generate(self, system: str, prompt: str) -> str:
        return self._chat(system, prompt, None, None)

    def generate_json(self, system: str, prompt: str, schema: dict, max_tokens: int = 400) -> str:
        """The model can only write JSON that fits `schema` (Ollama's structured output)."""
        return self._chat(system, prompt, schema, max_tokens)

    def _chat(self, system: str, prompt: str, schema: dict | None, max_tokens: int | None) -> str:
        options: dict = {"temperature": self.temperature, "num_ctx": self.context_tokens}
        if max_tokens:
            options["num_predict"] = max_tokens
        # without "think": False some models first write pages of thoughts, which takes many minutes here
        extra: dict = {"think": False, **({"format": schema} if schema else {})}
        body = json.dumps({
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "keep_alive": "30m",
            "options": options, **extra,
        }).encode("utf-8")
        req = urllib.request.Request(self.host.rstrip("/") + "/api/chat", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        # never use a proxy for the local model
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = json.loads(exc.read().decode("utf-8")).get("error", "")
            except Exception:
                pass
            if exc.code == 404:
                raise LLMUnavailable(f"The model {self.model} is not downloaded in Ollama "
                                     f"(run: ollama pull {self.model}). {detail}".strip()) from exc
            raise LLMUnavailable(f"Ollama answered with an error ({exc.code}). {detail}".strip()) from exc
        except (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, (socket.timeout, TimeoutError)) or isinstance(exc, (socket.timeout, TimeoutError)):
                raise LLMUnavailable(f"The model took longer than {self.timeout_seconds:.0f} s to answer.") from exc
            raise LLMUnavailable("Ollama is not running on this computer (start the Ollama app).") from exc
        except json.JSONDecodeError as exc:
            raise LLMUnavailable("Ollama sent an answer that could not be read.") from exc
        content = ((data or {}).get("message") or {}).get("content")
        if not isinstance(content, str):
            raise LLMUnavailable("Ollama sent an empty answer.")
        return content


def make_llm(settings: dict) -> LLM | None:
    """Build the model from config.yaml's `llm` section. backend: none -> quotes only, no model."""
    backend = str(settings.get("backend", "ollama")).lower()
    if backend in ("none", "off", ""):
        return None
    if backend != "ollama":
        raise ValueError(f"Unknown llm.backend {backend!r}; use ollama or none.")
    return OllamaLLM(model=settings.get("model", "qwen2.5:3b"),
                     host=settings.get("host", "http://127.0.0.1:11434"),
                     timeout_seconds=float(settings.get("timeout_seconds", 180)),
                     temperature=float(settings.get("temperature", 0.0)),
                     context_tokens=int(settings.get("context_tokens", 4096)))
