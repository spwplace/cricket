"""LLM backend abstract base."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypedDict


class Message(TypedDict):
    role: str  # "system" | "user" | "assistant"
    content: str


class LLM(ABC):
    """Minimal chat-completion interface."""

    model_name: str

    @abstractmethod
    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.8,
        max_tokens: int = 512,
        stop: list[str] | None = None,
    ) -> str: ...
