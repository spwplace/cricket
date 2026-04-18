"""The QDAIF loop.

Each generation:
  1. Sample a cast of `cast_size` characters from the population.
  2. Run a scene.
  3. Judge → FitnessReport (objective + BD).
  4. Add each cast member to the archive (same BD for now; counterfactual
     attribution is a P5 concern).
  5. Mutate an archive-sampled elite, add the child to the population.

This is deliberately dumb on purpose — we want to see what breaks before we
add mechanisms for it.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from uuid import UUID, uuid4

from .archive import MAPElitesArchive
from .cast import initial_population
from .judge import BD_BOUNDS, BD_SCHEMA, judge_scene
from .llm.base import LLM
from .models import ArchiveEntry, Character, FitnessReport, Scene
from .mutator import mutate_character
from .scene import run_scene

log = logging.getLogger(__name__)


@dataclass
class GenerationTrace:
    generation: int
    cast: list[UUID]
    scene: Scene
    fitness: FitnessReport
    child: Character | None


@dataclass
class EvolveResult:
    population: dict[UUID, Character]
    archive: MAPElitesArchive
    traces: list[GenerationTrace] = field(default_factory=list)


def evolve(
    llm: LLM,
    *,
    pop_size: int = 4,
    generations: int = 5,
    cast_size: int = 2,
    turns_per_scene: int = 6,
    setting: str = "a diner at 3am",
    bins_per_dim: int = 5,
    seed: int | None = None,
    initial_pop: list[Character] | None = None,
) -> EvolveResult:
    rng = random.Random(seed)
    pop_list = initial_pop or initial_population(
        pop_size, seed=rng.randrange(2**31) if seed is not None else None
    )
    population: dict[UUID, Character] = {c.id: c for c in pop_list}
    archive = MAPElitesArchive(bd_bounds=BD_BOUNDS, bd_schema=BD_SCHEMA, bins_per_dim=bins_per_dim)
    traces: list[GenerationTrace] = []

    for gen in range(generations):
        pool = list(population.values())
        cast = pool if len(pool) < cast_size else rng.sample(pool, cast_size)

        log.info("gen %d: cast=%s", gen, [c.name for c in cast])
        scene = run_scene(cast, setting, llm, turns=turns_per_scene)
        fitness = judge_scene(scene, cast, llm)
        log.info(
            "gen %d: objective=%.2f bd=%s rationale=%r",
            gen,
            fitness.objective,
            [round(x, 2) for x in fitness.bd],
            fitness.judges["main"].rationale[:80],
        )

        for c in cast:
            archive.add(
                ArchiveEntry(
                    id=uuid4(),
                    solution_id=c.id,
                    behavior_descriptor=fitness.bd,
                    bd_schema=BD_SCHEMA,
                    objective=fitness.objective,
                    generation=gen,
                )
            )

        child: Character | None = None
        parent_entry = archive.sample(rng)
        if parent_entry is not None and parent_entry.solution_id in population:
            parent = population[parent_entry.solution_id]
            child = mutate_character(
                parent,
                llm,
                feedback=fitness.judges["main"].rationale,
            )
            population[child.id] = child
            log.info(
                "gen %d: mutated %s -> %s (gen %d)", gen, parent.name, child.name, child.generation
            )

        traces.append(
            GenerationTrace(
                generation=gen,
                cast=[c.id for c in cast],
                scene=scene,
                fitness=fitness,
                child=child,
            )
        )

    return EvolveResult(population=population, archive=archive, traces=traces)
