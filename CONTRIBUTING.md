# Contributing

Thanks for helping improve **Dual Embeddings**.

## Development setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -e ".[dev]"
pytest -q
```

## Guidelines

1. Keep the **text** and **image** networks independent — do not couple their weights.
2. Prefer clear, annotated code over clever one-liners.
3. Add or update unit tests for every public API change.
4. Do not commit large binary weights, datasets, or secrets.
5. Match existing naming and docstring style.

## Pull requests

- Describe *why* the change is needed.
- Link related issues.
- Ensure `pytest` passes locally.
