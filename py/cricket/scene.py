"""Scene generation: round-robin beats driven by the LLM."""

from __future__ import annotations

from uuid import uuid4

from .llm.base import LLM
from .models import Beat, Character, Scene
from .prompts import parse_beat, scene_beat_prompt


def run_scene(
    cast: list[Character],
    setting: str,
    llm: LLM,
    *,
    turns: int = 6,
    temperature: float = 0.8,
) -> Scene:
    if len(cast) < 1:
        raise ValueError("scene requires at least one cast member")
    scene = Scene(id=uuid4(), cast=[c.id for c in cast], setting=setting, beats=[])
    by_id = {str(c.id): c for c in cast}
    for turn in range(turns):
        actor = cast[turn % len(cast)]
        messages = scene_beat_prompt(actor, scene, by_id)
        raw = llm.generate(messages, temperature=temperature, max_tokens=200)
        utterance = parse_beat(raw)
        scene.beats.append(Beat(turn=turn, actor=actor.id, utterance=utterance))
    return scene
