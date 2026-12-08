# Contributing to hallucination-verifier

Contributions are welcome!

## Local setup

```bash
pip install -e ".[dev]"
```

## Quality checks

Before opening a pull request, please make sure all checks pass:

```bash
ruff check src/ tests/ benchmarks/ examples/
ruff format --check src/ tests/ benchmarks/ examples/
mypy src/
pytest --cov=hallucination_verifier
python benchmarks/evaluate.py
```

## Design principles

- Keep the core package (`src/hallucination_verifier`) free of mandatory third-party runtime dependencies.
- Optional ML/server integrations belong behind lazy imports and extras in `pyproject.toml`.
- Add unit tests for every new detector signal, backend, or CLI flag.
