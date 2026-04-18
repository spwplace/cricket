"""Mock LLM for CI + smoke tests.

Deterministic given the message payload — hashes the messages, seeds a local
Random, and produces a plausible-ish output for each prompt kind (scene beat /
judge / mutator / generic). Good enough to exercise the pipeline end-to-end
without network or weights.
"""

from __future__ import annotations

import hashlib
import json
import random

from .base import LLM, Message

_BEAT_LINES = [
    "I don't know what you want me to say.",
    "Tell me what you saw.",
    "Get out. Just get out.",
    "I loved you once. It wasn't enough.",
    "This coffee is cold.",
    "You never called.",
    "That's the third time tonight you've lied to me.",
    "I'm tired. Let's just go home.",
    "There was a light on upstairs.",
    "Does she know?",
    "Keep your voice down.",
    "I'll think about it.",
]

_SEEDS = [
    "An ex-detective with a drinking problem and a grudge.",
    "A barista who remembers every order and every secret.",
    "A diner regular who refuses to leave at closing.",
    "A college student in love with their professor's child.",
    "A locksmith whose daughter hasn't come home.",
    "A priest who stopped believing last Thursday.",
    "A nurse working a double, hands still shaking.",
    "A courier who opens the packages.",
]


class MockLLM(LLM):
    model_name = "mock"

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.8,
        max_tokens: int = 512,
        stop: list[str] | None = None,
    ) -> str:
        key = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
        rng = random.Random(int(key[:16], 16))
        last = messages[-1]["content"].lower()
        kind = _infer_kind(last)

        if kind == "scene_beat":
            return json.dumps({"utterance": rng.choice(_BEAT_LINES)})
        if kind == "judge":
            return json.dumps(
                {
                    "overall": round(rng.uniform(3.0, 9.0), 2),
                    "assertiveness": round(rng.uniform(1.0, 10.0), 2),
                    "emotional_range": round(rng.uniform(1.0, 10.0), 2),
                    "rationale": rng.choice(
                        [
                            "Believable but low-stakes.",
                            "Characters felt distinct; pacing lagged.",
                            "Strong subtext, weak climax.",
                            "One voice dominated.",
                        ]
                    ),
                }
            )
        if kind == "mutator":
            return json.dumps(
                {
                    "big5": {
                        "o": round(rng.random(), 2),
                        "c": round(rng.random(), 2),
                        "e": round(rng.random(), 2),
                        "a": round(rng.random(), 2),
                        "n": round(rng.random(), 2),
                    },
                    "affect": {
                        "valence": round(rng.uniform(-1.0, 1.0), 2),
                        "arousal": round(rng.uniform(-1.0, 1.0), 2),
                        "dominance": round(rng.uniform(-1.0, 1.0), 2),
                    },
                    "values": {},
                    "prompt_seed": rng.choice(_SEEDS),
                }
            )
        return "Mock response."


def _infer_kind(last: str) -> str:
    if "score" in last or "judge" in last or "rate" in last:
        return "judge"
    if "persona" in last or "rewrite" in last or "mutate" in last:
        return "mutator"
    if "utterance" in last or "says" in last or "next line" in last or "respond" in last:
        return "scene_beat"
    return "generic"
