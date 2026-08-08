# Contributing

Thanks for helping improve `agentic-function`.

## Setup

```bash
pip install -e ".[dev,openai,anthropic]"
# or, with uv:
# uv sync --extra dev --extra openai --extra anthropic
```

## Checks

```bash
pytest tests/
ruff check agentic_function tests examples
```

- New behavior needs tests under `tests/`.
- Prefer Conventional Commits (`feat:`, `fix:`, `docs:`, …).
- Prompt / schema changes that alter model behavior need review like code changes.
- Do not commit secrets (API keys, local `.env` paths).

## Pull requests

1. Keep the change focused.
2. Note how you verified it (commands above, or a specific example).
3. Update `README.md` / `README.zh.md` when the public API or install steps change.
