set shell := ["bash", "-uc"]

# Show recipes
default:
    @just --list

# Install dev deps into a uv-managed venv
install:
    uv sync --extra dev

# Lint + type-check + test
check:
    uv run ruff check py tests
    uv run ruff format --check py tests
    uv run mypy
    uv run pytest -q

# Auto-format
fmt:
    uv run ruff format py tests
    uv run ruff check --fix py tests

# Sandbox smoke — uses MockLLM, no Gemma weights needed
smoke:
    CRICKET_MOCK_INFERENCE=1 uv run cricket evolve --pop-size 3 --generations 2

# Real Gemma via Ollama. Requires `ollama serve` on localhost:11434 and a model pulled.
# Example: ollama pull gemma2:2b  (or gemma2:9b / gemma2:27b)
gemma model="gemma2:2b" pop="4" gens="5":
    CRICKET_BACKEND=ollama CRICKET_MODEL={{model}} \
        uv run cricket evolve --pop-size {{pop}} --generations {{gens}}

# Real Gemma via llama-cpp-python. Requires `pip install -e .[llamacpp]` and a GGUF file.
gemma-gguf model_path pop="4" gens="5":
    CRICKET_BACKEND=llamacpp CRICKET_MODEL={{model_path}} \
        uv run cricket evolve --pop-size {{pop}} --generations {{gens}}

clean:
    rm -rf .venv .pytest_cache .mypy_cache .ruff_cache .cricket dist build *.egg-info
