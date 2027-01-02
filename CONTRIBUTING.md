# Contributing to ChatDoctor

Thank you for your interest in contributing to ChatDoctor!

## Development Setup

See [docs/DEVELOPMENT.md](./docs/DEVELOPMENT.md) for Python 3.12+ setup, running the GUI, retraining models, and running tests locally.

## Workflow

1. Fork the repository and create a branch from `main` (e.g., `feat/...` or `fix/...`).
2. Keep changes focused and add unit tests under `tests/` for new behavior or bug fixes.
3. Run lint and tests locally before opening a PR:
   ```bash
   ruff check src tests main.py disease_prediction_model_generator.py
   QT_QPA_PLATFORM=offscreen pytest tests/ -v
   ```
4. Open a Pull Request describing the motivation, changes, and verification steps.

## Pull Request Checks

Every PR runs `.github/workflows/ci.yml`:
- `ruff check` (style, imports, and static bug checks on Python 3.12)
- `pytest --cov=chatdoctor` (unit + offscreen GUI tests)

## Guidelines

- Never commit `.env`, API keys, or copyrighted third-party textbooks/datasets.
- Keep `pyproject.toml` and `requirements*.txt` in sync if dependencies change.
- Preserve clear medical disclaimers and avoid prompts that discourage seeking professional medical care.
