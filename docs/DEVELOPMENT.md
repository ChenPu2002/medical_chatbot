# Development Guide

## Environment Setup

`pyproject.toml` is the single source of truth for dependencies (`requirements.txt` and `requirements-test.txt` mirror it for plain pip workflows).

```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### Environment Variables (Optional)

Copy `.env.example` to `.env` if you want to test **AI Consult** or mount extra RAG documents:

```bash
cp .env.example .env
```

- `LLM_PROVIDER` — `auto` (default), `deepseek`, `openai`, or `custom`
- `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL` / `DEEPSEEK_BASE_URL` — auto-detected for DeepSeek (`https://api.deepseek.com`, `deepseek-chat`)
- `OPENAI_API_KEY` / `OPENAI_MODEL` / `OPENAI_BASE_URL` — OpenAI or any OpenAI-compatible gateway
- `RAG_CORPUS_DIR` — optional extra directory (or PATH-separated directories) of `.txt`/`.md` notes for local RAG

## Running the App

```bash
chatdoctor
# or
python main.py
```

## Retraining the Local Model

```bash
python disease_prediction_model_generator.py
```

This reads `data/training.csv`, trains a deterministic `RandomForestClassifier(n_estimators=100, random_state=42)`, and writes `model/rfc.model`. If `model/rfc.model` is ever missing or incompatible with an upgraded scikit-learn version, `DiseaseEngine` also retrains automatically on first use.

## Linting & Testing

```bash
# Lint
ruff check src tests main.py disease_prediction_model_generator.py

# Tests + coverage (headless-friendly)
QT_QPA_PLATFORM=offscreen pytest --cov=chatdoctor --cov-report=term-missing tests/
```

## Pre-PR Checklist

- [ ] `ruff check` passes with zero warnings
- [ ] `pytest tests/` passes completely
- [ ] No secrets (`.env`) or copyrighted datasets are staged
- [ ] `pyproject.toml` and `requirements*.txt` remain aligned if dependencies changed
