"""Character creation helpers.

`random_character` makes a fresh character with uniformly sampled persona
and a prompt_seed drawn from a small archetype list. Real casting can come
from the mutator later.
"""

from __future__ import annotations

import random
from uuid import uuid4

from .models import Affect, Big5, Character, PersonaManifold

ARCHETYPE_SEEDS = [
    "An ex-detective with a drinking problem and a grudge.",
    "A barista who remembers every order and every secret.",
    "A diner regular who refuses to leave at closing.",
    "A college student in love with their professor's child.",
    "A locksmith whose daughter hasn't come home.",
    "A priest who stopped believing last Thursday.",
    "A nurse working a double, hands still shaking.",
    "A courier who opens the packages.",
    "A retired safecracker with a month to live.",
    "A bookshop owner hiding a stolen manuscript.",
]


def random_character(name: str, *, seed: int | None = None) -> Character:
    rng = random.Random(seed)
    return Character(
        id=uuid4(),
        name=name,
        generation=0,
        parents=[],
        persona_manifold=PersonaManifold(
            big5=Big5(
                o=round(rng.random(), 3),
                c=round(rng.random(), 3),
                e=round(rng.random(), 3),
                a=round(rng.random(), 3),
                n=round(rng.random(), 3),
            ),
            affect=Affect(
                valence=round(rng.uniform(-1.0, 1.0), 3),
                arousal=round(rng.uniform(-1.0, 1.0), 3),
                dominance=round(rng.uniform(-1.0, 1.0), 3),
            ),
        ),
        prompt_seed=rng.choice(ARCHETYPE_SEEDS),
    )


def initial_population(size: int, *, seed: int | None = None) -> list[Character]:
    rng = random.Random(seed)
    names = [f"char_{i:02d}" for i in range(size)]
    return [random_character(n, seed=rng.randrange(2**31)) for n in names]
