# Architecture Overview (v2.0 — ChatDoctor × `pi`)

## High-Level Design

ChatDoctor v2.0 is a PyQt5 + `QWebEngineView` desktop workspace natively driven by a sandboxed **`pi --mode rpc`** subprocess (`@earendil-works/pi-coding-agent`). Instead of splitting offline ML and LLM chat into isolated modes, the LLM orchestrates ChatDoctor's deterministic local medical engines directly through four read-only tools and three Agent Skills, while `pi` manages streaming, tool loops, session trees, branching (`Fork`), and standalone HTML export.

## Process & Module Map

```text
main.py / `chatdoctor` CLI
  └── chatdoctor.main
        └── chatdoctor.gui (ChatWindow, Sidebar, TopBar, QWebChannel, _PiEventBridge)
              ├── chatdoctor.gui_template (HTML/CSS/JS streaming canvas, Tool Timeline, Brief card)
              ├── chatdoctor.pi_sessions  (session scanner, transcript normalizer, /skill expansion)
              └── chatdoctor.pi_runtime   (PiRpcClient — strict binary LF JSONL over stdin/stdout)
                    │
                    ▼  subprocess: pi --mode rpc --no-builtin-tools --no-extensions --no-skills --no-mcp
                  pi_extension/index.ts (DeepSeek / Custom providers + 4 read-only medical tools)
                  skills/{triage,meds,brief}/SKILL.md
                    │
                    ▼  stdin/stdout JSON: python -m chatdoctor.tools <tool>
                  chatdoctor.tools
                    ├── chatdoctor.engine (DiseaseEngine, FuzzySymptomMatcher, MedicineStore)
                    └── chatdoctor.rag    (LocalKnowledgeRetriever — TF-IDF + disk cache)
```

| Module | Responsibility |
| --- | --- |
| `chatdoctor/paths.py` | CWD-independent resolution for `data/`, `model/`, `.cache/`, `.chatdoctor/sessions/`, `pi_extension/`, `skills/`, and `RAG_CORPUS_DIR`. |
| `chatdoctor/engine.py` | Lazy-loaded `DiseaseEngine` (auto-retrains `rfc.model` if missing/incompatible), cached `FuzzySymptomMatcher`, deterministic follow-up ranking, and cached `MedicineStore`. |
| `chatdoctor/rag.py` | Local TF-IDF retriever (`LocalKnowledgeRetriever`) over built-in medical knowledge triples and user-mounted `.txt`/`.md` files with fingerprinted disk caching. |
| `chatdoctor/tools.py` | Deterministic medical tools API and stdin/stdout JSON CLI (`predict_disease`, `lookup_medicine`, `search_medical_kb`, `generate_visit_brief`). |
| `chatdoctor/pi_extension/index.ts` | Native `pi` extension registering DeepSeek (`deepseek-chat`, `deepseek-reasoner`), optional custom OpenAI-compatible endpoints, and the four read-only medical tools with abort propagation. |
| `chatdoctor/skills/*/SKILL.md` | Agent Skills (`/triage`, `/meds`, `/brief`) loaded on demand by `pi --skill`. |
| `chatdoctor/pi_sessions.py` | `.jsonl` consultation tree scanner (`Today` / `Earlier`), multi-turn tool-loop transcript normalizer, and shorthand slash-skill expansion. |
| `chatdoctor/pi_runtime.py` | `PiRpcClient` managing the sandboxed `pi` subprocess with binary LF framing, background stdout/stderr pumps, request-ID correlation, and typed `PiRpcEvent` streaming. |
| `chatdoctor/gui.py` & `gui_template.py` | PyQt5 desktop workspace with session sidebar, Fork/Export HTML/Settings controls, live streaming Markdown, collapsible tool timelines, and inline Pre-Visit Clinical Brief cards. |

## Security & Sandboxing Guarantees

- **No shell or file-mutation tools**: `pi` is launched with `--no-builtin-tools --no-extensions --no-skills --no-prompt-templates --no-themes --no-context-files --no-mcp`, exposing only ChatDoctor's four read-only medical tools (`readOnlyHint: true`, `destructiveHint: false`).
- **Credentials never in argv or Git**: API keys are passed strictly through child-process environment variables, stored only in git-ignored `.env`, and `.chatdoctor/` session files are git-ignored.
- **Strict framing & XSS safety**: RPC framing splits exclusively on LF (`0x0A`) over raw bytes (preserving `U+2028`/`U+2029` inside JSON strings); all Python → JS calls go through `build_js_call()` with `</` and separator escaping, and Markdown rendering HTML-escapes raw text first.
