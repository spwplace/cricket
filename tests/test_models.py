"""Model round-trip + schema conformance."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from cricket.cast import random_character
from cricket.models import (
    Affect,
    ArchiveEntry,
    Beat,
    Big5,
    Character,
    FitnessReport,
    JudgeScore,
    PersonaManifold,
    Scene,
)

SCHEMAS = Path(__file__).parent.parent / "schemas"


def _load_schema(name: str) -> dict[str, object]:
    return json.loads((SCHEMAS / f"{name}.schema.json").read_text())


def test_random_character_roundtrips() -> None:
    c = random_character("alice", seed=42)
    raw = c.model_dump_json()
    c2 = Character.model_validate_json(raw)
    assert c == c2


def test_random_character_validates_against_schema() -> None:
    c = random_character("alice", seed=42)
    jsonschema.validate(instance=c.model_dump(mode="json"), schema=_load_schema("character"))


def test_big5_bounds_enforced() -> None:
    with pytest.raises(ValueError):
        Big5(o=1.5, c=0.5, e=0.5, a=0.5, n=0.5)


def test_affect_bounds_enforced() -> None:
    with pytest.raises(ValueError):
        Affect(valence=1.5, arousal=0.0, dominance=0.0)


def test_scene_schema() -> None:
    c = random_character("alice", seed=1)
    scene = Scene(
        cast=[c.id],
        setting="a diner",
        beats=[Beat(turn=0, actor=c.id, utterance="hi")],
    )
    jsonschema.validate(instance=scene.model_dump(mode="json"), schema=_load_schema("scene"))


def test_archive_entry_schema() -> None:
    c = random_character("a", seed=0)
    e = ArchiveEntry(
        solution_id=c.id,
        behavior_descriptor=[3.0, 7.0],
        bd_schema="test",
        objective=5.5,
        generation=0,
    )
    jsonschema.validate(instance=e.model_dump(mode="json"), schema=_load_schema("archive_entry"))


def test_fitness_schema() -> None:
    c = random_character("a", seed=0)
    scene = Scene(cast=[c.id], setting="x")
    fr = FitnessReport(
        scene_id=scene.id,
        objective=5.0,
        judges={"main": JudgeScore(score=5.0, rationale="ok", ref_model="mock")},
        bd=[1.0, 2.0],
    )
    jsonschema.validate(instance=fr.model_dump(mode="json"), schema=_load_schema("fitness"))


def test_persona_manifold_compose() -> None:
    pm = PersonaManifold(
        big5=Big5(o=0.1, c=0.2, e=0.3, a=0.4, n=0.5),
        affect=Affect(valence=-0.5, arousal=0.2, dominance=0.0),
        values={"loyalty": 0.9},
    )
    assert pm.values["loyalty"] == 0.9
    assert pm.affect.valence == -0.5
