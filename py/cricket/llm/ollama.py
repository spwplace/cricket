"""Ollama HTTP backend. Talks to /api/chat on a local Ollama server."""

from __future__ import annotations

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import LLM, Message


class OllamaLLM(LLM):
    def __init__(
        self,
        model: str = "gemma2:2b",
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model_name = model
        self.host = host.rstrip("/")
        self._client = httpx.Client(timeout=timeout)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.8,
        max_tokens: int = 512,
        stop: list[str] | None = None,
    ) -> str:
        payload: dict[str, object] = {
            "model": self.model_name,
            "messages": list(messages),
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if stop:
            opts = payload["options"]
            assert isinstance(opts, dict)
            opts["stop"] = stop
        r = self._client.post(f"{self.host}/api/chat", json=payload)
        r.raise_for_status()
        data = r.json()
        msg = data.get("message", {})
        content = msg.get("content", "")
        assert isinstance(content, str)
        return content

    def close(self) -> None:
        self._client.close()
