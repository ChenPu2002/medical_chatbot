# Changelog

All notable changes to ChatDoctor are documented in this file.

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
