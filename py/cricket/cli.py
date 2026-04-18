"""CLI entrypoint. `cricket --help` to see subcommands."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .archive import MAPElitesArchive
from .cast import initial_population, random_character
from .evolve import evolve as run_evolve
from .judge import judge_scene
from .llm import make_llm
from .scene import run_scene

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()

DEFAULT_STATE_DIR = Path(".cricket")
DEFAULT_ARCHIVE_PATH = DEFAULT_STATE_DIR / "archive.json"
DEFAULT_CHAR_DIR = DEFAULT_STATE_DIR / "characters"


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
    )


@app.callback()
def _root(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    _setup_logging(verbose)


# --------------------------------------------------------------------------
# cast
# --------------------------------------------------------------------------


@app.command("cast")
def cmd_cast(
    name: str = typer.Option(..., "--name"),
    seed: int | None = typer.Option(None, "--seed"),
    out: Path = typer.Option(DEFAULT_CHAR_DIR, "--out-dir"),
    print_json: bool = typer.Option(True, "--print/--no-print"),
) -> None:
    """Create a new character with a random persona and write to disk."""
    c = random_character(name, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{c.name}.json"
    path.write_text(c.model_dump_json(indent=2))
    if print_json:
        console.print_json(c.model_dump_json())
    console.print(f"[green]wrote[/green] {path}")


# --------------------------------------------------------------------------
# scene
# --------------------------------------------------------------------------


@app.command("scene")
def cmd_scene(
    cast_names: str = typer.Option(..., "--cast", help="comma-separated character names"),
    setting: str = typer.Option("a diner at 3am", "--setting"),
    turns: int = typer.Option(6, "--turns"),
    char_dir: Path = typer.Option(DEFAULT_CHAR_DIR, "--char-dir"),
    judge: bool = typer.Option(False, "--judge/--no-judge"),
) -> None:
    """Run a scene with the named cast; optionally run the judge."""
    from .models import Character

    llm = make_llm()
    cast = []
    for nm in [s.strip() for s in cast_names.split(",") if s.strip()]:
        p = char_dir / f"{nm}.json"
        if not p.exists():
            raise typer.BadParameter(f"character not found: {p}")
        cast.append(Character.model_validate_json(p.read_text()))

    scene = run_scene(cast, setting, llm, turns=turns)
    console.print_json(scene.model_dump_json())

    if judge:
        report = judge_scene(scene, cast, llm)
        console.print_json(report.model_dump_json())


# --------------------------------------------------------------------------
# evolve
# --------------------------------------------------------------------------


@app.command("evolve")
def cmd_evolve(
    pop_size: int = typer.Option(4, "--pop-size"),
    generations: int = typer.Option(5, "--generations"),
    cast_size: int = typer.Option(2, "--cast-size"),
    turns: int = typer.Option(6, "--turns"),
    setting: str = typer.Option("a diner at 3am", "--setting"),
    bins: int = typer.Option(5, "--bins"),
    seed: int | None = typer.Option(None, "--seed"),
    archive_path: Path = typer.Option(DEFAULT_ARCHIVE_PATH, "--archive"),
    transcripts: Path = typer.Option(DEFAULT_STATE_DIR / "transcripts", "--transcripts"),
) -> None:
    """Run the QDAIF loop. Writes the archive and per-generation transcripts."""
    llm = make_llm()

    # Seed from an existing population (archive solutions currently on disk)
    initial = initial_population(pop_size, seed=seed)

    result = run_evolve(
        llm,
        pop_size=pop_size,
        generations=generations,
        cast_size=cast_size,
        turns_per_scene=turns,
        setting=setting,
        bins_per_dim=bins,
        seed=seed,
        initial_pop=initial,
    )

    result.archive.save(archive_path)
    transcripts.mkdir(parents=True, exist_ok=True)
    for trace in result.traces:
        dest = transcripts / f"gen_{trace.generation:03d}.json"
        dest.write_text(
            json.dumps(
                {
                    "generation": trace.generation,
                    "cast": [str(u) for u in trace.cast],
                    "scene": trace.scene.model_dump(mode="json"),
                    "fitness": trace.fitness.model_dump(mode="json"),
                    "child_id": str(trace.child.id) if trace.child else None,
                    "child_seed": trace.child.prompt_seed if trace.child else None,
                },
                indent=2,
            )
        )

    _print_archive_summary(result.archive)
    console.print(f"[green]archive saved[/green] → {archive_path}")
    console.print(f"[green]transcripts[/green] → {transcripts}")


# --------------------------------------------------------------------------
# archive
# --------------------------------------------------------------------------


@app.command("archive")
def cmd_archive(
    action: str = typer.Argument("ls", help="ls | show"),
    top: int = typer.Option(10, "--top"),
    archive_path: Path = typer.Option(DEFAULT_ARCHIVE_PATH, "--archive"),
) -> None:
    """Inspect the MAP-Elites archive on disk."""
    if not archive_path.exists():
        console.print(f"[yellow]no archive at[/yellow] {archive_path}")
        raise typer.Exit(1)
    arch = MAPElitesArchive.load(archive_path)
    if action == "ls":
        _print_archive_summary(arch, top=top)
    elif action == "show":
        console.print_json(json.dumps(arch.to_dict(), indent=2))
    else:
        raise typer.BadParameter(f"unknown archive action: {action}")


def _print_archive_summary(arch: MAPElitesArchive, *, top: int = 10) -> None:
    table = Table(title=f"MAP-Elites ({arch.bd_schema})")
    table.add_column("cell")
    table.add_column("objective", justify="right")
    table.add_column("gen", justify="right")
    table.add_column("bd")
    table.add_column("solution")
    for cell, entry in sorted(arch.cells.items()):
        table.add_row(
            str(cell),
            f"{entry.objective:.2f}",
            str(entry.generation),
            str([round(x, 2) for x in entry.behavior_descriptor]),
            str(entry.solution_id)[:8],
        )
    console.print(table)
    console.print(
        f"coverage: {arch.coverage():.1%} ({len(arch)}/{arch.bins ** len(arch.bd_bounds)} cells)"
    )
    if arch.cells:
        best = arch.top(1)[0]
        console.print(
            f"best: obj={best.objective:.2f} bd={[round(x, 2) for x in best.behavior_descriptor]} "
            f"sol={str(best.solution_id)[:8]}"
        )
        _ = top  # reserved for future trimming


if __name__ == "__main__":
    app()
