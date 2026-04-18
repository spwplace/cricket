"""LLM-as-mutator. Rewrites a parent persona, optionally with judge feedback."""

from __future__ import annotations

from uuid import uuid4

from pydantic import ValidationError

from .llm.base import LLM
from .models import Affect, Big5, Character, PersonaManifold
from .prompts import mutator_prompt, parse_mutator


def mutate_character(
    parent: Character,
    llm: LLM,
    *,
    feedback: str = "",
    temperature: float = 0.9,
) -> Character:
    raw = llm.generate(mutator_prompt(parent, feedback), temperature=temperature, max_tokens=400)
    parsed = parse_mutator(raw)
    if parsed is None:
        # Degenerate fallback: copy the parent, tick generation, leave a note.
        return Character(
            id=uuid4(),
            name=f"{parent.name}_m{parent.generation + 1}",
            generation=parent.generation + 1,
            parents=[parent.id],
            persona_manifold=parent.persona_manifold.model_copy(deep=True),
            prompt_seed=parent.prompt_seed,
            meta={"mutation_failed": True, "raw": raw[:200]},
        )

    try:
        pm = PersonaManifold(
            big5=Big5(**parsed["big5"]),
            affect=Affect(**parsed["affect"]),
            values=parsed.get("values", {}),
        )
    except (ValidationError, TypeError, KeyError):
        pm = parent.persona_manifold.model_copy(deep=True)

    return Character(
        id=uuid4(),
        name=f"{parent.name}_m{parent.generation + 1}",
        generation=parent.generation + 1,
        parents=[parent.id],
        persona_manifold=pm,
        prompt_seed=str(parsed.get("prompt_seed") or parent.prompt_seed),
    )
