# cricket — Plan

## Status: MVP in Python, single package

**Target question** — the only one that matters for now: *does an LLM-mutator +
LLM-judge + MAP-Elites loop, driven by local Gemma, produce characters that
feel evolved, and in what ways does it fail?*

We'll answer this with a weekend's worth of runs on a laptop. Everything
downstream (categorical spine, DEL oracle, SAE-feature axes, Rust inference
core) is **deferred** until the answer justifies them. The survey that
motivated this project is kept in git history; its composed stack is an
aspiration, not a commitment.

## What exists now

- **`py/cricket/`** — single Python package, roughly 8 modules.
  - `models.py` — pydantic types for Character, Scene, Beat, ArchiveEntry, FitnessReport.
  - `llm/` — thin backend trait with Mock / Ollama / llama.cpp implementations.
  - `cast.py` — character creation from prompt seeds.
  - `scene.py` — run a scene: N characters, K turns, each actor prompted in turn.
  - `judge.py` — LLM-as-judge scores a scene across a handful of axes.
  - `mutator.py` — LLM-as-mutator rewrites a sampled persona given judge feedback.
  - `archive.py` — MAP-Elites with configurable behavior-descriptor bounds + bins.
  - `evolve.py` — the loop.
  - `cli.py` — typer CLI: `cricket cast | scene | evolve | archive`.
- **`schemas/`** — JSON Schema for Character, Scene, ArchiveEntry, FitnessReport.
  These are the contract. Pydantic models mirror them.
- **`tests/`** — unit + smoke tests, all runnable in sandbox via MockLLM.

## Backends

| Backend   | When              | Install                          |
|-----------|-------------------|----------------------------------|
| `mock`    | Sandbox / CI      | nothing                          |
| `ollama`  | Your laptop       | `ollama pull gemma2:2b`          |
| `llamacpp`| Your laptop       | `pip install -e '.[llamacpp]'` + a GGUF |

Gemma target: the `gemma2:2b` Ollama tag works well for fast iteration on a
laptop; upgrade to `gemma2:9b` or `gemma2:27b` when you want quality scenes.
("gemma4" is aspirational naming; we use whatever Ollama actually serves.)

## What's deferred (and why)

- **Rust inference core with activation hooks** — premature. We don't know
  whether feature-keyed axes help yet. `llama-cpp-python` is enough to ship.
- **Haskell categorical spine** — it types composition; you can't type a
  composition that doesn't exist. Revisit when the Python loop stabilizes and
  we hit a real typing problem (ensemble credit assignment is the likely trigger).
- **DEL epistemic oracle** — scaffoldable in ~200 lines of Python if it turns
  out to matter. Not day-1.
- **SAE-feature behavior descriptors** — needs activation hooks, which needs
  Rust/candle or nnsight. Deferred with hooks.
- **DPO / preference optimization** — kicks in only after we're training, not
  when we're driving inference. Post-MVP.

## Non-goals for MVP

- Cross-language protocol parity. Schemas are Python's source of truth.
- Blob store for activations. We're not capturing activations.
- Performance. Correctness, legibility, reproducibility first.

## How to run

```bash
just install           # uv sync --extra dev
just check             # ruff + mypy + pytest, sandbox-safe
just smoke             # end-to-end with MockLLM
just gemma model=gemma2:2b pop=4 gens=5      # real Gemma via Ollama on your laptop
```

## What we'll learn from the first real run

- Do evolved personas diverge from their prompt seeds, or collapse back?
- Does the MAP-Elites archive fill, or does it cluster in one cell?
- Do judge scores drift? (Early signal of the reward-non-stationarity problem.)
- Do mutations preserve identity in ways a reader would notice?

If the answers are mostly "yes / yes / mild / partially" — the loop is worth
extending. If they're "no / yes / severe / never" — we've learned something
cheap and go a different direction.
