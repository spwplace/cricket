"""End-to-end smoke over the MockLLM."""

from __future__ import annotations

from pathlib import Path

from cricket.archive import MAPElitesArchive
from cricket.cast import initial_population
from cricket.evolve import evolve
from cricket.judge import judge_scene
from cricket.llm import MockLLM, make_llm
from cricket.models import Character
from cricket.scene import run_scene


def test_make_llm_returns_mock_under_env() -> None:
    llm = make_llm()
    assert isinstance(llm, MockLLM)


def test_scene_produces_beats_per_turn() -> None:
    llm = MockLLM()
    cast = initial_population(2, seed=7)
    scene = run_scene(cast, "a diner", llm, turns=4)
    assert len(scene.beats) == 4
    assert {b.actor for b in scene.beats} == {c.id for c in cast}


def test_judge_yields_bd_in_bounds() -> None:
    llm = MockLLM()
    cast = initial_population(2, seed=11)
    scene = run_scene(cast, "a diner", llm, turns=2)
    report = judge_scene(scene, cast, llm)
    assert 0.0 <= report.objective <= 10.0
    assert len(report.bd) == 2
    for v in report.bd:
        assert 0.0 <= v <= 10.0


def test_evolve_runs_and_fills_archive() -> None:
    llm = MockLLM()
    result = evolve(
        llm,
        pop_size=3,
        generations=3,
        cast_size=2,
        turns_per_scene=3,
        bins_per_dim=5,
        seed=123,
    )
    # archive should accumulate at least something
    assert len(result.archive) >= 1
    # population should grow by child-per-generation (possibly fewer if sample misses)
    assert len(result.population) >= 3
    # every trace has a scene with beats and a fitness
    for t in result.traces:
        assert len(t.scene.beats) == 3
        assert 0.0 <= t.fitness.objective <= 10.0


def test_evolve_archive_persists(tmp_path: Path) -> None:
    llm = MockLLM()
    result = evolve(llm, pop_size=2, generations=2, seed=0, bins_per_dim=4)
    path = tmp_path / "arch.json"
    result.archive.save(path)
    loaded = MAPElitesArchive.load(path)
    assert len(loaded) == len(result.archive)


def test_children_inherit_generation() -> None:
    llm = MockLLM()
    result = evolve(llm, pop_size=2, generations=2, seed=1, bins_per_dim=3)
    kids = [c for c in result.population.values() if c.generation > 0]
    if kids:  # sampling might miss on tiny pop/gens; check when present
        for k in kids:
            assert k.parents
            assert k.generation >= 1


def test_character_json_roundtrip_through_cli_path(tmp_path: Path) -> None:
    c = initial_population(1, seed=99)[0]
    path = tmp_path / f"{c.name}.json"
    path.write_text(c.model_dump_json(indent=2))
    c2 = Character.model_validate_json(path.read_text())
    assert c == c2
