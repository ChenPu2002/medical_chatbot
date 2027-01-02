# Changelog

All notable changes to ChatDoctor are documented in this file.

## [2.0.0] - 2027-01-03

### Added
- **Native `pi --mode rpc` runtime (`chatdoctor.pi_runtime`, `chatdoctor.pi_sessions`)**: long-lived sandboxed subprocess controller using strict binary LF JSONL framing, continuous stdout/stderr readers, typed streaming event dispatch, persistent `.chatdoctor/sessions/*.jsonl` consultation history, branching (`Fork`), and standalone `Export HTML` reports.
- **Sandboxed medical tools backend (`chatdoctor.tools`) & `pi` extension (`src/chatdoctor/pi_extension/`)**: registers DeepSeek (`deepseek-chat`, `deepseek-reasoner`) and custom OpenAI-compatible providers plus four read-only local medical tools (`predict_disease`, `lookup_medicine`, `search_medical_kb`, `generate_visit_brief`) while running `pi` with `--no-builtin-tools --no-extensions --no-skills --no-context-files --no-mcp`.
- **Modular medical Agent Skills (`src/chatdoctor/skills/`)**: added `/triage`, `/meds`, and `/brief` workflows following the Agent Skills specification.
- **Redesigned ChatDoctor × `pi` Desktop Workspace (`chatdoctor.gui`, `chatdoctor.gui_template`)**: left consultation history sidebar (`Today` / `Earlier`), real-time token streaming with instant `Stop` (`abort`), collapsible Agent Tool Call timelines (confidence bars, medicine tables, RAG provenance cards), inline Pre-Visit Clinical Brief cards, slash-skill composer bar, and Settings runtime hot-restart.

### Changed
- Replaced the legacy dual-mode (`Local Check` vs `AI Consult`) UI with a unified agentic workspace where the LLM autonomously orchestrates local ML prediction, medicine lookup, and local RAG tools per turn.

## [1.0.0] - 2027-01-03

### Added
- **Package structure (`src/chatdoctor/`) & `pyproject.toml`**: installable package with `chatdoctor` console entry point and CWD-independent resource path resolution (`paths.py`).
- **Integrated local RAG (`chatdoctor.rag`)**: lightweight TF-IDF retriever with on-disk index caching over built-in medical knowledge triples (`data/rag_data/`) plus optional external `.txt`/`.md` folders via `RAG_CORPUS_DIR`.
- **Redesigned desktop UI (`chatdoctor.gui`)**: clinical light theme, segmented `Local Check` / `AI Consult` switcher, live `RAG` toggle, clinical disclaimer banner, clickable `QWebChannel` quick-reply chips, expandable reference citations, and off-main-thread `QThread` request handling with typing indicator.
- **First-class DeepSeek & multi-provider support (`chatdoctor.llm`)**: auto-detects `DEEPSEEK_API_KEY` (`https://api.deepseek.com`, `deepseek-chat` / `deepseek-reasoner`), supports OpenAI and custom OpenAI-compatible endpoints, and includes an in-app **Settings** dialog that persists to git-ignored `.env`.
- **Automated quality gate**: streamlined `.github/workflows/ci.yml` running `ruff` and `pytest` (including offscreen GUI tests).

### Fixed
- **Medicine lookup**: fixed broken second-step index filtering in medicine search, eliminated repeated 17 MB CSV reloads, and hardened against regex metacharacters and invalid numeric input.
- **API conversation memory & stage guidance**: persisted both user and assistant messages in multi-turn history and wired stage guidance prompts into requests instead of discarding them.
- **Safety & compliance**: removed unsafe prompt instructions that discouraged consulting healthcare professionals and added explicit medical disclaimers.
- **GUI security & state hygiene**: replaced raw JS template-string interpolation with JSON-serialized calls (`build_js_call`) + HTML-escaped Markdown rendering; fixed `Reset` to cleanly clear state in both modes; handled empty follow-up symptom lists gracefully.
- **Deterministic symptom follow-ups**: replaced unseeded random follow-up selection with deterministic discriminative ranking.

### Removed
- Removed redundant `RAG_code/` directory (broken file-handle upload and deprecated Assistants beta implementation).
- Removed 18 copyrighted commercial medical textbooks (~89 MB) from `data/rag_data/` in favor of bundled triples + user-mounted `RAG_CORPUS_DIR`.
- Removed unused runtime dependencies (`nltk`, `gensim`), unused `model/svc.model`, and stale legacy configs (`environment.yml`, `.pylintrc`, `.github/labeler.yml`).
