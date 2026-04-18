"""MAP-Elites archive behavior."""

from __future__ import annotations

import random
from pathlib import Path
from uuid import uuid4

import pytest

from cricket.archive import MAPElitesArchive
from cricket.models import ArchiveEntry


def _entry(bd: list[float], obj: float, gen: int = 0) -> ArchiveEntry:
    return ArchiveEntry(
        solution_id=uuid4(),
        behavior_descriptor=bd,
        bd_schema="two_axis",
        objective=obj,
        generation=gen,
    )


def _arch() -> MAPElitesArchive:
    return MAPElitesArchive(
        bd_bounds=[(0.0, 10.0), (0.0, 10.0)],
        bd_schema="two_axis",
        bins_per_dim=5,
    )


def test_add_first_accepted() -> None:
    a = _arch()
    assert a.add(_entry([3.0, 7.0], 5.0))
    assert len(a) == 1


def test_add_improvement_replaces() -> None:
    a = _arch()
    a.add(_entry([3.0, 7.0], 5.0))
    improved = _entry([3.0, 7.0], 6.0)
    assert a.add(improved)
    (only,) = a.cells.values()
    assert only.solution_id == improved.solution_id


def test_add_worse_rejected() -> None:
    a = _arch()
    a.add(_entry([3.0, 7.0], 5.0))
    assert not a.add(_entry([3.0, 7.0], 4.0))
    assert len(a) == 1


def test_different_cells_coexist() -> None:
    a = _arch()
    a.add(_entry([1.0, 1.0], 5.0))
    a.add(_entry([9.0, 9.0], 3.0))
    assert len(a) == 2


def test_schema_mismatch_rejected() -> None:
    a = _arch()
    bad = ArchiveEntry(
        solution_id=uuid4(),
        behavior_descriptor=[1.0, 1.0],
        bd_schema="different",
        objective=5.0,
        generation=0,
    )
    with pytest.raises(ValueError):
        a.add(bad)


def test_cell_bounds_clamped() -> None:
    a = _arch()
    # BD beyond upper bound should still land in last bin.
    a.add(_entry([100.0, 100.0], 1.0))
    a.add(_entry([-5.0, -5.0], 1.0))
    assert len(a) == 2


def test_coverage() -> None:
    a = _arch()  # 5^2 = 25 cells
    for i in range(5):
        for j in range(5):
            a.add(_entry([i * 2.0 + 0.1, j * 2.0 + 0.1], 1.0))
    assert len(a) == 25
    assert a.coverage() == 1.0


def test_sample_respects_rng() -> None:
    a = _arch()
    a.add(_entry([1.0, 1.0], 5.0))
    a.add(_entry([9.0, 9.0], 3.0))
    rng = random.Random(0)
    chosen = a.sample(rng)
    assert chosen is not None
    assert chosen in a.cells.values()


def test_sample_empty_returns_none() -> None:
    assert _arch().sample(random.Random(0)) is None


def test_roundtrip(tmp_path: Path) -> None:
    a = _arch()
    a.add(_entry([1.0, 1.0], 5.0, gen=2))
    a.add(_entry([9.0, 9.0], 3.0, gen=7))
    p = tmp_path / "arch.json"
    a.save(p)
    b = MAPElitesArchive.load(p)
    assert a.bd_schema == b.bd_schema
    assert a.bins == b.bins
    assert a.bd_bounds == b.bd_bounds
    assert set(a.cells.keys()) == set(b.cells.keys())
    for k in a.cells:
        assert a.cells[k].objective == b.cells[k].objective
