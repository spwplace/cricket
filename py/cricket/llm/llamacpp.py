"""llama-cpp-python backend. Local GGUF inference, no server needed."""

from __future__ import annotations

from typing import Any

from .base import LLM, Message


class LlamaCppLLM(LLM):
    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        **kwargs: Any,
    ) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise RuntimeError(
                "llama-cpp-python not installed. Run: uv pip install -e '.[llamacpp]'"
            ) from e
        self.model_name = model_path
        self._llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
            **kwargs,
        )

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.8,
        max_tokens: int = 512,
        stop: list[str] | None = None,
    ) -> str:
        out = self._llm.create_chat_completion(
            messages=list(messages),
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
        )
        choices = out["choices"]
        content = choices[0]["message"]["content"]
        assert isinstance(content, str)
        return content
