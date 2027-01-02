# Architecture Overview

## High-Level Design

ChatDoctor is a PyQt5 desktop application organized as a single `src/chatdoctor` package with no duplicated RAG branch. It supports two complementary consultation modes:

1. **Local Check (`TreePredictor`)**: 100% offline symptom checking (fuzzy matching + deterministic discriminative follow-up questions + Random Forest classifier) and cached medicine usage lookup.
2. **AI Consult (`APIPredictor`)**: multi-turn OpenAI-compatible LLM chat with optional **integrated local RAG** (`LocalKnowledgeRetriever`) and citation display.

## Module Map

```text
main.py / `chatdoctor` CLI
  └── chatdoctor.main
        └── chatdoctor.gui (ChatWindow, QWebChannel bridge, QThread ResponseWorker)
              └── chatdoctor.predictors
                    ├── TreePredictor  ──> chatdoctor.engine (DiseaseEngine, MedicineStore)
                    └── APIPredictor   ──> chatdoctor.llm    (LLMClient)
                                       └── chatdoctor.rag    (LocalKnowledgeRetriever)
```

| Module | Responsibility |
| --- | --- |
| `chatdoctor/paths.py` | CWD-independent resolution for `data/`, `model/`, `.cache/`, and `RAG_CORPUS_DIR`. |
| `chatdoctor/engine.py` | Lazy-loaded `DiseaseEngine` (auto-retrains `rfc.model` if missing/incompatible), cached `FuzzySymptomMatcher`, deterministic follow-up ranking, and cached `MedicineStore`. |
| `chatdoctor/rag.py` | Lightweight local TF-IDF retriever (`LocalKnowledgeRetriever`) supporting built-in medical knowledge triples and user-mounted `.txt`/`.md` files, with fingerprinted disk caching. |
| `chatdoctor/llm.py` | Lazy multi-provider wrapper (`LLMClient`) with DeepSeek auto-detection, OpenAI/custom `base_url` support, `.env` persistence (`save_env_settings`), and user-friendly `LLMError` handling. |
| `chatdoctor/predictors.py` | Explicit `TreePhase` state machine (`TreePredictor`) and multi-turn RAG-aware `APIPredictor`, returning unified `PredictorReply` payloads (text, quick-reply chips, RAG citations). |
| `chatdoctor/gui.py` | PyQt5 main window + embedded HTML/CSS/JS chat view communicating via JSON-serialized calls and `QWebChannel`; runs inference in a background `QThread`. |

## Key Engineering Guarantees

- **Zero import-time disk I/O**: importing `chatdoctor.engine`, `chatdoctor.rag`, or `chatdoctor.llm` does not read CSVs, load models, or require an API key.
- **XSS / JS-injection safety**: all Python → JS updates pass through `json.dumps` (`build_js_call`), and Markdown rendering HTML-escapes raw text before formatting.
- **Clean session isolation**: `New session` resets both predictors' internal state and conversation history completely.
