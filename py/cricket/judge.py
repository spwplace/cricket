"""LLM-as-judge. Produces a FitnessReport with a 2-D BD for MAP-Elites.

BD axes are (assertiveness, emotional_range), both on [0, 10]. These are
deliberately judge-provided rather than computed from the text — the whole
premise of QDAIF is that the LLM *is* the diversity sensor.
"""

from __future__ import annotations

from .llm.base import LLM
from .models import Character, FitnessReport, JudgeScore, Scene
from .prompts import judge_prompt, parse_judge

BD_SCHEMA = "assertiveness_x_emotional_range"
BD_BOUNDS: list[tuple[float, float]] = [(0.0, 10.0), (0.0, 10.0)]


def judge_scene(
    scene: Scene,
    cast: list[Character],
    llm: LLM,
    *,
    temperature: float = 0.2,
) -> FitnessReport:
    by_id = {str(c.id): c for c in cast}
    messages = judge_prompt(scene, by_id)
    raw = llm.generate(messages, temperature=temperature, max_tokens=400)
    parsed = parse_judge(raw)
    return FitnessReport(
        scene_id=scene.id,
        objective=float(parsed["overall"]),
        judges={
            "main": JudgeScore(
                score=float(parsed["overall"]),
                rationale=str(parsed["rationale"]),
                ref_model=llm.model_name,
            )
        },
        bd=[float(parsed["assertiveness"]), float(parsed["emotional_range"])],
    )
