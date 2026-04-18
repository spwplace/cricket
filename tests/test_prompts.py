"""Prompt builders + tolerant parsers."""

from __future__ import annotations

from cricket.cast import random_character
from cricket.models import Beat, Scene
from cricket.prompts import (
    judge_prompt,
    mutator_prompt,
    parse_beat,
    parse_judge,
    parse_mutator,
    scene_beat_prompt,
)


def test_scene_beat_prompt_mentions_actor() -> None:
    alice = random_character("alice", seed=1)
    bob = random_character("bob", seed=2)
    scene = Scene(cast=[alice.id, bob.id], setting="a diner")
    msgs = scene_beat_prompt(alice, scene, {str(alice.id): alice, str(bob.id): bob})
    assert msgs[0]["role"] == "system"
    user = msgs[1]["content"]
    assert "alice" in user
    assert "bob" in user
    assert "diner" in user


def test_parse_beat_strict_json() -> None:
    assert parse_beat('{"utterance":"hi"}') == "hi"


def test_parse_beat_fenced_json() -> None:
    assert parse_beat('```json\n{"utterance":"hi"}\n```') == "hi"


def test_parse_beat_fallback_to_text() -> None:
    out = parse_beat("just some prose")
    assert "prose" in out


def test_parse_judge_clamps() -> None:
    parsed = parse_judge(
        '{"overall": 50, "assertiveness": -5, "emotional_range": 99, "rationale":"x"}'
    )
    assert parsed["overall"] == 10.0
    assert parsed["assertiveness"] == 0.0
    assert parsed["emotional_range"] == 10.0


def test_parse_judge_unparseable_is_safe() -> None:
    parsed = parse_judge("this is not json at all")
    assert parsed["overall"] == 0.0
    assert "unparseable" in parsed["rationale"]


def test_parse_mutator_missing_keys_returns_none() -> None:
    assert parse_mutator('{"big5": {}}') is None


def test_parse_mutator_accepts_full() -> None:
    raw = (
        '{"big5":{"o":0.5,"c":0.5,"e":0.5,"a":0.5,"n":0.5},'
        '"affect":{"valence":0.1,"arousal":0.2,"dominance":0.3},'
        '"values":{},"prompt_seed":"a new seed"}'
    )
    obj = parse_mutator(raw)
    assert obj is not None
    assert obj["prompt_seed"] == "a new seed"


def test_judge_prompt_includes_transcript() -> None:
    alice = random_character("alice", seed=1)
    scene = Scene(
        cast=[alice.id],
        setting="a diner",
        beats=[Beat(turn=0, actor=alice.id, utterance="hello")],
    )
    msgs = judge_prompt(scene, {str(alice.id): alice})
    assert "hello" in msgs[1]["content"]


def test_mutator_prompt_includes_feedback() -> None:
    alice = random_character("alice", seed=1)
    msgs = mutator_prompt(alice, feedback="too passive")
    assert "too passive" in msgs[1]["content"]
