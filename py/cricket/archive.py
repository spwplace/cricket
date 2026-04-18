"""MAP-Elites archive.

Elite-per-cell, keyed by discretized behavior descriptors. No pyribs
dependency — a dict-of-cells is enough for our bin counts.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from uuid import UUID

from .models import ArchiveEntry

Cell = tuple[int, ...]


class MAPElitesArchive:
    def __init__(
        self,
        bd_bounds: list[tuple[float, float]],
        *,
        bd_schema: str,
        bins_per_dim: int = 10,
    ) -> None:
        if bins_per_dim < 1:
            raise ValueError("bins_per_dim must be >= 1")
        self.bd_bounds = bd_bounds
        self.bd_schema = bd_schema
        self.bins = bins_per_dim
        self.cells: dict[Cell, ArchiveEntry] = {}

    # ----- core ops ------------------------------------------------------

    def _cell(self, bd: Iterable[float]) -> Cell:
        idx = []
        for v, (lo, hi) in zip(bd, self.bd_bounds, strict=True):
            if hi <= lo:
                idx.append(0)
                continue
            b = int((v - lo) / (hi - lo) * self.bins)
            idx.append(max(0, min(self.bins - 1, b)))
        return tuple(idx)

    def add(self, entry: ArchiveEntry) -> bool:
        """Insert if cell is empty or entry improves on the elite. Returns True if accepted."""
        if entry.bd_schema != self.bd_schema:
            raise ValueError(
                f"archive schema mismatch: entry={entry.bd_schema!r} archive={self.bd_schema!r}"
            )
        cell = self._cell(entry.behavior_descriptor)
        existing = self.cells.get(cell)
        if existing is None or entry.objective > existing.objective:
            self.cells[cell] = entry
            return True
        return False

    def sample(self, rng: Any) -> ArchiveEntry | None:
        """Uniform random elite."""
        if not self.cells:
            return None
        chosen: ArchiveEntry = rng.choice(list(self.cells.values()))
        return chosen

    def top(self, k: int = 10) -> list[ArchiveEntry]:
        return sorted(self.cells.values(), key=lambda e: e.objective, reverse=True)[:k]

    def by_solution(self, solution_id: UUID) -> ArchiveEntry | None:
        for e in self.cells.values():
            if e.solution_id == solution_id:
                return e
        return None

    def coverage(self) -> float:
        """Fraction of possible cells occupied."""
        total = self.bins ** len(self.bd_bounds)
        if total == 0:
            return 0.0
        return float(len(self.cells)) / float(total)

    def __len__(self) -> int:
        return len(self.cells)

    # ----- persistence ---------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "bd_schema": self.bd_schema,
            "bd_bounds": self.bd_bounds,
            "bins_per_dim": self.bins,
            "cells": [
                {"cell": list(cell), "entry": entry.model_dump(mode="json")}
                for cell, entry in sorted(self.cells.items())
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MAPElitesArchive:
        bounds: list[tuple[float, float]] = [(float(b[0]), float(b[1])) for b in data["bd_bounds"]]
        arch = cls(
            bd_bounds=bounds,
            bd_schema=data["bd_schema"],
            bins_per_dim=data["bins_per_dim"],
        )
        for item in data["cells"]:
            entry = ArchiveEntry.model_validate(item["entry"])
            arch.cells[tuple(item["cell"])] = entry
        return arch

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> MAPElitesArchive:
        return cls.from_dict(json.loads(path.read_text()))
