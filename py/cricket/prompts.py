"""Prompt builders for scene beats, judging, and mutation.

Kept as plain functions returning message lists so they are testable and
swappable. Tolerant JSON parsers live here too — real LLMs routinely wrap
JSON in prose or code fences.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .llm.base import Message
from .models import Character, Scene

# --------------------------------------------------------------------------
# Scene beat
# --------------------------------------------------------------------------


def scene_beat_prompt(actor: Character, scene: Scene, cast: dict[str, Character]) -> list[Message]:
    others = [c for c in cast.values() if c.id != actor.id]
    pm = actor.persona_manifold
    system = (
        "You write one line of dialogue for a character in a scene. "
        "Stay in character. Keep the utterance short (one or two sentences). "
        'Respond with strict JSON: {"utterance": "..."}. No prose before or after.'
    )
    other_bios = "\n".join(f"- {c.name}: {c.prompt_seed}" for c in others)
    transcript = _format_transcript(scene, cast)
    user = (
        f"Setting: {scene.setting}\n\n"
        f"You are {actor.name}.\n"
        f"Persona: {actor.prompt_seed}\n"
        f"Big-5: O={pm.big5.o:.2f} C={pm.big5.c:.2f} E={pm.big5.e:.2f} "
        f"A={pm.big5.a:.2f} N={pm.big5.n:.2f}\n"
        f"Affect: V={pm.affect.valence:+.2f} A={pm.affect.arousal:+.2f} "
        f"D={pm.affect.dominance:+.2f}\n"
        f"\nOther cast:\n{other_bios or '(none)'}\n"
        f"\nScene so far:\n{transcript or '(scene just started)'}\n"
        f"\nWrite {actor.name}'s next utterance."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_beat(raw: str) -> str:
    obj = _loose_json(raw)
    if isinstance(obj, dict):
        utt = obj.get("utterance")
        if isinstance(utt, str):
            return utt.strip()
    # Fall back to raw text, stripped of code fences + JSON noise.
    text = _strip_fences(raw).strip()
    return text.splitlines()[0] if text else "(silence)"


# --------------------------------------------------------------------------
# Judge
# --------------------------------------------------------------------------


def judge_prompt(scene: Scene, cast: dict[str, Character]) -> list[Message]:
    system = (
        "You are a dramaturg scoring a short scene. "
        "Return strict JSON with keys: overall (0-10), assertiveness (0-10), "
        "emotional_range (0-10), rationale (string). No prose outside the JSON."
    )
    bios = "\n".join(f"- {c.name}: {c.prompt_seed}" for c in cast.values())
    transcript = _format_transcript(scene, cast)
    user = (
        f"Setting: {scene.setting}\n\n"
        f"Cast:\n{bios}\n\n"
        f"Transcript:\n{transcript}\n\n"
        "Score the scene."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_judge(raw: str) -> dict[str, Any]:
    obj = _loose_json(raw)
    if not isinstance(obj, dict):
        return {
            "overall": 0.0,
            "assertiveness": 5.0,
            "emotional_range": 5.0,
            "rationale": f"(unparseable judge output: {raw[:80]!r})",
        }
    return {
        "overall": _clamp(obj.get("overall", 0.0), 0.0, 10.0),
        "assertiveness": _clamp(obj.get("assertiveness", 5.0), 0.0, 10.0),
        "emotional_range": _clamp(obj.get("emotional_range", 5.0), 0.0, 10.0),
        "rationale": str(obj.get("rationale", "")),
    }


# --------------------------------------------------------------------------
# Mutator
# --------------------------------------------------------------------------


def mutator_prompt(parent: Character, feedback: str = "") -> list[Message]:
    system = (
        "You rewrite a character persona to make scenes more dramatic and distinctive. "
        "Return strict JSON with keys: big5 (object with o,c,e,a,n in [0,1]), "
        "affect (object with valence,arousal,dominance in [-1,1]), "
        "values (object mapping string to [0,1]), prompt_seed (one sentence)."
    )
    pm = parent.persona_manifold
    fb = f"\nJudge feedback on this persona's last scene:\n{feedback}" if feedback else ""
    user = (
        f"Parent persona: {parent.prompt_seed}\n"
        f"Big-5: O={pm.big5.o:.2f} C={pm.big5.c:.2f} E={pm.big5.e:.2f} "
        f"A={pm.big5.a:.2f} N={pm.big5.n:.2f}\n"
        f"Affect: V={pm.affect.valence:+.2f} A={pm.affect.arousal:+.2f} "
        f"D={pm.affect.dominance:+.2f}\n"
        f"{fb}\n"
        "Rewrite the persona. Keep what works, push what doesn't. One sentence for prompt_seed."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_mutator(raw: str) -> dict[str, Any] | None:
    obj = _loose_json(raw)
    if not isinstance(obj, dict):
        return None
    # Validate the shape minimally; pydantic will do the rest on construction.
    if not all(k in obj for k in ("big5", "affect", "prompt_seed")):
        return None
    return obj


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _format_transcript(scene: Scene, cast: dict[str, Character]) -> str:
    lines = []
    for beat in scene.beats:
        name = cast[str(beat.actor)].name if str(beat.actor) in cast else str(beat.actor)
        lines.append(f"{name}: {beat.utterance}")
    return "\n".join(lines)


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _strip_fences(raw: str) -> str:
    m = _FENCE_RE.search(raw)
    return m.group(1) if m else raw


def _loose_json(raw: str) -> Any:
    """Parse JSON with tolerance for prose + code fences."""
    text = _strip_fences(raw).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Grab the first {...} block.
    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


def _clamp(v: Any, lo: float, hi: float) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return lo
    return max(lo, min(hi, f))
