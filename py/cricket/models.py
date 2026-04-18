"""Pydantic models. Mirror the JSON Schemas under /schemas.

These are the canonical types everything else is built on. If a field here
changes, update the matching schema file.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class Big5(BaseModel):
    model_config = ConfigDict(extra="forbid")
    o: float = Field(ge=0.0, le=1.0)
    c: float = Field(ge=0.0, le=1.0)
    e: float = Field(ge=0.0, le=1.0)
    a: float = Field(ge=0.0, le=1.0)
    n: float = Field(ge=0.0, le=1.0)


class Affect(BaseModel):
    model_config = ConfigDict(extra="forbid")
    valence: float = Field(ge=-1.0, le=1.0)
    arousal: float = Field(ge=-1.0, le=1.0)
    dominance: float = Field(ge=-1.0, le=1.0)


class PersonaManifold(BaseModel):
    model_config = ConfigDict(extra="forbid")
    big5: Big5
    affect: Affect
    values: dict[str, float] = Field(default_factory=dict)


class Character(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: UUID = Field(default_factory=uuid4)
    name: str
    generation: int = 0
    parents: list[UUID] = Field(default_factory=list)
    persona_manifold: PersonaManifold
    prompt_seed: str
    meta: dict[str, Any] = Field(default_factory=dict)


class Beat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turn: int = Field(ge=0)
    actor: UUID
    utterance: str
    hidden: bool = False
    appraisal_delta: dict[str, float] = Field(default_factory=dict)


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: UUID = Field(default_factory=uuid4)
    cast: list[UUID]
    setting: str = ""
    beats: list[Beat] = Field(default_factory=list)


class JudgeScore(BaseModel):
    model_config = ConfigDict(extra="forbid")
    score: float
    rationale: str = ""
    ref_model: str


class FitnessReport(BaseModel):
    """Scene-level fitness. BD is the MAP-Elites descriptor."""

    model_config = ConfigDict(extra="forbid")
    scene_id: UUID
    objective: float
    judges: dict[str, JudgeScore]
    bd: list[float]
    counterfactuals: list[dict[str, Any]] = Field(default_factory=list)
    shapley: dict[str, float] = Field(default_factory=dict)


class ArchiveEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: UUID = Field(default_factory=uuid4)
    solution_id: UUID
    behavior_descriptor: list[float]
    bd_schema: str
    objective: float
    generation: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
