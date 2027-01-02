# ChatDoctor — Desktop Health Information Assistant

<div align="center">

![Python](https://img.shields.io/badge/python-3.12%2B-0E6BA8.svg)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15.11%2B-1B7A68.svg)
![CI](https://github.com/ChenPu2002/medical_chatbot/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-546A76.svg)

*A desktop health information assistant combining offline ML symptom checking, medicine lookup, and OpenAI-compatible LLM consultation with integrated local RAG.*

</div>

> **Medical Disclaimer:** ChatDoctor is intended strictly for educational and informational reference. It is not a medical device and does not provide clinical diagnoses or prescriptions. Always consult a qualified healthcare professional for medical advice, diagnosis, or treatment.

---

## Features

- **Offline Local Check (`Local Check` mode)** — runs 100% locally with zero API keys or network access:
  - **Symptom Checker**: fuzzy spell correction + deterministic discriminative follow-up questions + Random Forest disease prediction with confidence scores and precautions.
  - **Medicine Lookup**: fast cached substring search over `data/medicine_use.csv` to view documented medicine uses.
- **LLM Consultation + Integrated Local RAG (`AI Consult` mode)**:
  - **First-class DeepSeek & OpenAI support**: automatically selects DeepSeek when `DEEPSEEK_API_KEY` is set (`https://api.deepseek.com`, `deepseek-chat` / `deepseek-reasoner`), or configure OpenAI / any OpenAI-compatible gateway directly from `.env` or the in-app **Settings** dialog.
  - **Built-in Local RAG**: TF-IDF retrieval with on-disk caching over the bundled medical knowledge triples (`data/rag_data/`), plus optional user-mounted `.txt`/`.md` notes via `RAG_CORPUS_DIR` — no external vector DB or cloud file upload required.
  - Expandable citation panel showing which local references grounded each answer.
- **Modern Clinical Desktop UI (PyQt5 + QWebEngineView)**:
  - Segmented mode switcher, live RAG toggle, clickable quick-reply chips (symptoms, Yes/No, medicine selections), asynchronous background requests with typing indicators, and safe JSON/Markdown rendering.

---

## Quick Start

### Prerequisites

- **Python 3.12+**
- *(Optional)* An OpenAI or OpenAI-compatible API key — only needed for **AI Consult** mode. **Local Check** works completely offline.

### Install & Run

```bash
git clone https://github.com/ChenPu2002/medical_chatbot.git
cd medical_chatbot

python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

Launch the desktop app:

```bash
chatdoctor
# or
python main.py
```

### Configure AI Consult & Optional External RAG Corpus

Copy `.env.example` to `.env` and fill in what you need:

```bash
cp .env.example .env
```

```env
# DeepSeek (auto-detected when DEEPSEEK_API_KEY is set)
DEEPSEEK_API_KEY=your_deepseek_api_key_here
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_BASE_URL=https://api.deepseek.com

# Or OpenAI / custom OpenAI-compatible endpoint
# OPENAI_API_KEY=your_api_key_here
# OPENAI_MODEL=gpt-4o-mini
# OPENAI_BASE_URL=https://api.openai.com/v1

# Optional: mount additional local .txt/.md medical notes for RAG
# RAG_CORPUS_DIR=/path/to/your/notes
```

You can also click **Settings** in the app header to switch between DeepSeek, OpenAI, and custom endpoints at runtime.

---

## Project Structure

```text
├── pyproject.toml                       # Package metadata, dependencies, pytest & ruff config
├── main.py                              # Convenience launcher (`python main.py`)
├── disease_prediction_model_generator.py # Offline Random Forest retraining script
├── inference_model_training.ipynb       # Exploratory model evaluation notebook
├── src/chatdoctor/
│   ├── main.py                          # CLI entry point (`chatdoctor`)
│   ├── gui.py                           # PyQt5 + QWebEngineView desktop UI
│   ├── predictors.py                    # TreePredictor & APIPredictor state machines
│   ├── engine.py                        # Lazy-loaded DiseaseEngine & MedicineStore
│   ├── llm.py                           # Lazy OpenAI-compatible client wrapper
│   ├── rag.py                           # Local TF-IDF RAG retriever with disk cache
│   └── paths.py                         # CWD-independent data/model/cache path resolution
├── data/                                # Datasets & built-in medical knowledge triples
├── model/rfc.model                      # Pretrained Random Forest classifier (auto-retrains if missing)
├── tests/                               # Unit and offscreen GUI tests (pytest)
└── docs/                                # Architecture, development, CI/CD, data, and FAQ docs
```

---

## Development & Testing

```bash
pip install -e ".[dev]"
ruff check src tests main.py disease_prediction_model_generator.py
QT_QPA_PLATFORM=offscreen pytest --cov=chatdoctor tests/
```

To retrain the local Random Forest model from `data/training.csv`:

```bash
python disease_prediction_model_generator.py
```

---

## Documentation

- [Architecture](./docs/ARCHITECTURE.md) — module boundaries, state machine, and RAG data flow
- [Development Guide](./docs/DEVELOPMENT.md) — local setup, testing, linting, and retraining
- [Data Reference](./docs/DATA.md) — datasets, built-in knowledge triples, and `RAG_CORPUS_DIR`
- [CI/CD Guide](./docs/CI_CD.md) — GitHub Actions quality gate
- [FAQ](./docs/FAQ.md) — common questions and regional API tips
- [Changelog](./CHANGELOG.md) — version history

---

## License

MIT License — see [LICENSE](./LICENSE) for details.
