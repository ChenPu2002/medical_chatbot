# CI/CD Guide

ChatDoctor uses a single, low-noise GitHub Actions workflow (`.github/workflows/ci.yml`) triggered on `push` to `main` and on every `pull_request`.

## Workflow: `lint-and-test`

1. Sets up **Python 3.12** on `ubuntu-latest` with pip caching.
2. Installs headless Qt5 system libraries required by `PyQt5` / `PyQtWebEngine`.
3. Installs the package with dev extras (`pip install -e ".[dev]"`).
4. Runs **`ruff check`** across `src/`, `tests/`, `main.py`, and `disease_prediction_model_generator.py`.
5. Runs **`pytest --cov=chatdoctor`** with `QT_QPA_PLATFORM=offscreen` covering:
   - `DiseaseEngine`, `FuzzySymptomMatcher`, and `MedicineStore`
   - `LocalKnowledgeRetriever` (triples, free-text chunking, disk cache)
   - `LLMClient` error handling and message forwarding
   - `TreePredictor` & `APIPredictor` conversation state machines
   - GUI JS-serialization safety and headless `ChatWindow` mode switching/reset

Scheduled dependency/stale bots are intentionally omitted so the repository stays quiet unless human changes are proposed.

## Running Locally

```bash
ruff check src tests main.py disease_prediction_model_generator.py
QT_QPA_PLATFORM=offscreen pytest --cov=chatdoctor --cov-report=term-missing tests/
```
