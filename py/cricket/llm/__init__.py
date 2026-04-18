"""LLM backends. Small surface: one method, `generate`, returns a string.

Backend selection via env vars, in priority order:

- `CRICKET_MOCK_INFERENCE=1` → MockLLM (deterministic, for CI/smoke).
- `CRICKET_BACKEND=ollama`   → OllamaLLM, talks to http://localhost:11434.
- `CRICKET_BACKEND=llamacpp` → LlamaCppLLM, requires llama-cpp-python + a GGUF.

The model tag / path is `CRICKET_MODEL`. Defaults: `gemma2:2b` for ollama.
"""

from __future__ import annotations

import os

from .base import LLM, Message
from .mock import MockLLM

__all__ = ["LLM", "Message", "MockLLM", "make_llm"]


def make_llm() -> LLM:
    """Construct an LLM backend from env."""
    if os.getenv("CRICKET_MOCK_INFERENCE"):
        return MockLLM()

    backend = os.getenv("CRICKET_BACKEND", "ollama").lower()
    if backend == "ollama":
        from .ollama import OllamaLLM

        return OllamaLLM(
            model=os.getenv("CRICKET_MODEL", "gemma2:2b"),
            host=os.getenv("CRICKET_OLLAMA_HOST", "http://localhost:11434"),
        )
    if backend == "llamacpp":
        from .llamacpp import LlamaCppLLM

        model_path = os.getenv("CRICKET_MODEL")
        if not model_path:
            raise RuntimeError(
                "CRICKET_BACKEND=llamacpp requires CRICKET_MODEL=/path/to/model.gguf"
            )
        return LlamaCppLLM(model_path=model_path)
    if backend == "mock":
        return MockLLM()

    raise RuntimeError(f"unknown CRICKET_BACKEND={backend!r}")
