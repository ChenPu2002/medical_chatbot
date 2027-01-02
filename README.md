# ChatDoctor × `pi` — Sandboxed Desktop Health Workspace

<div align="center">

![Python](https://img.shields.io/badge/python-3.12%2B-0E6BA8.svg)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15.11%2B-0E7C7B.svg)
![pi Runtime](https://img.shields.io/badge/runtime-pi%20RPC%20sandboxed-132226.svg)
![CI](https://github.com/ChenPu2002/medical_chatbot/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-546A76.svg)

*A desktop clinical information workspace natively powered by `pi --mode rpc`, unifying local ML disease prediction, local medicine lookup, TF-IDF medical RAG, persistent consultation trees, and one-click HTML visit briefs.*

</div>

> **Medical Disclaimer:** ChatDoctor is intended strictly for educational and informational reference. It is not a medical device and does not provide clinical diagnoses or prescriptions. Always consult a qualified healthcare professional for medical advice, diagnosis, or treatment.

---

## Highlights (v2.0)

- **Native `pi --mode rpc` Agent Runtime (Sandboxed)**
  - Runs `pi` with `--no-builtin-tools --no-extensions --no-skills --no-context-files --no-mcp` so shell/filesystem editing tools are completely disabled.
  - Exposes four read-only, deterministic local medical tools through a bundled TypeScript extension (`src/chatdoctor/pi_extension/index.ts`) backed by `python -m chatdoctor.tools`:
    - `predict_disease` — fuzzy symptom correction, Random Forest probability ranking, and discriminative follow-up questions.
    - `lookup_medicine` — cached search over `data/medicine_use.csv` by drug name or documented indication.
    - `search_medical_kb` — local TF-IDF RAG over built-in medical knowledge triples (`data/rag_data/`) plus optional external `.txt`/`.md` notes via `RAG_CORPUS_DIR`.
    - `generate_visit_brief` — structured Pre-Visit Clinical Brief with red-flag warnings and clinician questions.
- **Modular Medical Agent Skills (`src/chatdoctor/skills/`)**
  - `/triage` (`/skill:triage`): structured symptom triage with local ML + KB grounding and red-flag screening.
  - `/meds` (`/skill:meds`): medication uses, active ingredient safety checks, and precautions.
  - `/brief` (`/skill:brief`): synthesize the active consultation into a doctor-ready Pre-Visit Clinical Brief.
- **Clinical Desktop Workspace (`PyQt5` + `QWebEngineView`)**
  - **Left consultation history sidebar** (`Today` / `Earlier`) backed by persisted `.chatdoctor/sessions/*.jsonl` trees.
  - **Live token streaming & instant Stop (`abort`)** with real-time collapsible **Agent Tool Call timelines** (confidence bars, medicine tables, RAG provenance cards, per-step latency).
  - **Fork & Export HTML**: clone any consultation branch to explore alternatives without overwriting history, or export a standalone HTML report with full reasoning and tool trace for your clinic appointment.
  - **First-class DeepSeek, OpenAI & Custom Providers**: auto-detects `DEEPSEEK_API_KEY` (`deepseek-chat` / `deepseek-reasoner`) and supports hot-restarting the runtime from **Settings**.

---

## Quick Start

### Prerequisites

- **Python 3.12+**
- **`pi` CLI (`@earendil-works/pi-coding-agent`)** installed on `PATH` (or configured via `PI_BIN` / **Settings**):
  ```bash
  npm install -g @earendil-works/pi-coding-agent
  pi --version
  ```
- A **DeepSeek**, **OpenAI**, or OpenAI-compatible API key.

### Install & Run

```bash
git clone https://github.com/ChenPu2002/medical_chatbot.git
cd medical_chatbot

python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

Configure `.env` (or use the in-app **Settings** dialog):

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

Launch the desktop workspace:

```bash
chatdoctor
# or
python main.py
```

---

## Project Structure

```text
├── pyproject.toml                       # Package metadata, dependencies, pytest & ruff config
├── main.py                              # Convenience launcher (`python main.py`)
├── disease_prediction_model_generator.py # Offline Random Forest retraining script
├── src/chatdoctor/
│   ├── main.py                          # CLI entry point (`chatdoctor`)
│   ├── gui.py                           # PyQt5 workspace (sidebar, top bar, Settings, pi bridge)
│   ├── gui_template.py                  # Streaming HTML/CSS/JS canvas, tool timeline & brief cards
│   ├── pi_runtime.py                    # Native `pi --mode rpc` subprocess controller (LF JSONL)
│   ├── pi_sessions.py                   # `.jsonl` session scanner, transcript normalizer, skill expansion
│   ├── tools.py                         # Deterministic medical tools API + JSON CLI (`-m chatdoctor.tools`)
│   ├── pi_extension/
│   │   ├── index.ts                     # `pi` extension registering DeepSeek/Custom providers & 4 tools
│   │   └── system_prompt.md             # Clinical safety & tool-first system prompt
│   ├── skills/
│   │   ├── triage/SKILL.md              # `/triage` structured symptom triage workflow
│   │   ├── meds/SKILL.md                # `/meds` medication & safety reference workflow
│   │   └── brief/SKILL.md               # `/brief` Pre-Visit Clinical Brief workflow
│   ├── engine.py                        # Lazy-loaded DiseaseEngine & MedicineStore
│   ├── rag.py                           # Local TF-IDF RAG retriever with disk cache
│   ├── llm.py                           # Provider presets & `.env` settings persistence
│   └── paths.py                         # CWD-independent data/model/cache/session path resolution
├── data/                                # Datasets & built-in medical knowledge triples
├── model/rfc.model                      # Pretrained Random Forest classifier (auto-retrains if missing)
├── tests/                               # Unit, RPC protocol, skills, and offscreen GUI tests
└── docs/                                # Architecture, development, CI/CD, data, and FAQ docs
```

---

## Development & Testing

```bash
pip install -e ".[dev]"
ruff check src tests main.py disease_prediction_model_generator.py
QT_QPA_PLATFORM=offscreen QTWEBENGINE_DISABLE_SANDBOX=1 pytest --cov=chatdoctor tests/
```

To test the local medical tools CLI directly without starting the GUI:

```bash
python -m chatdoctor.tools predict_disease --args '{"symptoms": ["high fever", "headache", "chills"]}'
python -m chatdoctor.tools lookup_medicine --args '{"query": "paracetamol", "limit": 5}'
python -m chatdoctor.tools search_medical_kb --args '{"query": "fever headache chills", "top_k": 3}'
```

---

## Documentation

- [Architecture](./docs/ARCHITECTURE.md) — `pi` RPC runtime, sandboxed tools, skills, and GUI data flow
- [Development Guide](./docs/DEVELOPMENT.md) — local setup, testing, linting, and retraining
- [Data Reference](./docs/DATA.md) — datasets, built-in knowledge triples, and `RAG_CORPUS_DIR`
- [CI/CD Guide](./docs/CI_CD.md) — GitHub Actions quality gate
- [FAQ](./docs/FAQ.md) — common questions and provider tips
- [Changelog](./CHANGELOG.md) — version history

---

## License

MIT License — see [LICENSE](./LICENSE) for details.
