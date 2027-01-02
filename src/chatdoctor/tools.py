"""Deterministic local medical tools exposed to the ``pi`` agent runtime.

Provides four read-only, sandboxed clinical helper tools backed by ChatDoctor's
local ML classifier, medicine catalog, and TF-IDF knowledge base:

- ``predict_disease``: Fuzzy-matches symptoms, runs the Random Forest classifier,
  and proposes high-signal discriminative follow-up questions.
- ``lookup_medicine``: Searches the local medicine catalog by drug name or
  documented indication.
- ``search_medical_kb``: Queries the local TF-IDF medical RAG knowledge base
  (including any user-mounted ``RAG_CORPUS_DIR`` files).
- ``generate_visit_brief``: Formats a structured Pre-Visit Brief ready for
  in-app rendering and HTML export.

Can be invoked directly from Python or over stdin/stdout JSON via::

    python -m chatdoctor.tools <tool_name>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from chatdoctor.engine import DiseaseEngine, MedicineStore
from chatdoctor.rag import LocalKnowledgeRetriever

DISCLAIMER = (
    "Educational reference only — not a medical diagnosis or prescription. "
    "Consult a qualified healthcare professional for clinical evaluation."
)

_DEFAULT_ENGINE: DiseaseEngine | None = None
_DEFAULT_MEDICINES: MedicineStore | None = None
_DEFAULT_RETRIEVER: LocalKnowledgeRetriever | None = None


def _get_engine(engine: DiseaseEngine | None = None) -> DiseaseEngine:
    global _DEFAULT_ENGINE
    if engine is not None:
        return engine
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = DiseaseEngine()
    return _DEFAULT_ENGINE


def _get_medicines(store: MedicineStore | None = None) -> MedicineStore:
    global _DEFAULT_MEDICINES
    if store is not None:
        return store
    if _DEFAULT_MEDICINES is None:
        _DEFAULT_MEDICINES = MedicineStore()
    return _DEFAULT_MEDICINES


def _get_retriever(retriever: LocalKnowledgeRetriever | None = None) -> LocalKnowledgeRetriever:
    global _DEFAULT_RETRIEVER
    if retriever is not None:
        return retriever
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = LocalKnowledgeRetriever()
    return _DEFAULT_RETRIEVER


def predict_disease(
    symptoms: Sequence[str],
    *,
    top_k: int = 5,
    engine: DiseaseEngine | None = None,
) -> dict[str, Any]:
    """Match ``symptoms`` against the local ML model and rank candidate diseases."""
    eng = _get_engine(engine)
    clamped_k = max(1, min(int(top_k), 10))

    raw_symptoms = [str(item).strip() for item in symptoms if str(item).strip()]
    matched: list[str] = []
    seen: set[str] = set()
    unmatched: list[str] = []
    corrections: dict[str, str] = {}

    known_set = set(eng.symptom_names)
    for raw in raw_symptoms:
        normalized = raw.lower().replace(" ", "_")
        if normalized in known_set:
            chosen = normalized
        else:
            _, conf, candidates = eng.search_symptoms(raw)
            if conf == 1 and candidates:
                chosen = candidates[0]
                if chosen.replace("_", " ").lower() != raw.lower():
                    corrections[raw] = chosen.replace("_", " ")
            else:
                unmatched.append(raw)
                continue

        if chosen not in seen:
            seen.add(chosen)
            matched.append(chosen)

    if not matched:
        sample_symptoms = [name.replace("_", " ") for name in eng.symptom_names[:12]]
        return {
            "matched_symptoms": [],
            "unmatched_symptoms": unmatched,
            "corrections": corrections,
            "top_condition": None,
            "candidates": [],
            "followup_symptoms": [],
            "sample_known_symptoms": sample_symptoms,
            "summary": "No known model symptoms matched the provided input.",
            "disclaimer": DISCLAIMER,
        }

    # Run full probability ranking so callers can inspect up to top_k candidates.
    import numpy as np
    import pandas as pd

    result = eng.diagnose(matched)
    assert eng._model is not None  # populated by diagnose()
    input_vector = np.zeros(len(eng.symptom_names), dtype=float)
    sdict = eng.symptoms_dict
    for key in matched:
        if key in sdict:
            input_vector[sdict[key]] = 1.0
    features = pd.DataFrame([input_vector], columns=eng.symptom_names)
    probs = eng._model.predict_proba(features)[0]
    classes = list(eng._model.classes_)
    ranked_idx = np.argsort(probs)[::-1][:clamped_k]

    descriptions = eng.descriptions
    precautions = eng.precautions
    candidates: list[dict[str, Any]] = []
    for idx in ranked_idx:
        prob = float(probs[idx])
        if prob <= 0.0 and len(candidates) >= 1:
            continue
        name = str(classes[idx]).strip()
        candidates.append(
            {
                "disease": name,
                "probability": round(prob, 4),
                "percent": round(prob * 100, 1),
                "description": descriptions.get(name, ""),
                "precautions": precautions.get(name, []),
            }
        )

    matched_readable = {m.replace("_", " ").lower() for m in matched}
    followups: list[str] = []
    for symptom_key in matched:
        for candidate in eng.select_followup_symptoms(symptom_key, max_questions=6):
            if candidate.lower() not in matched_readable and candidate not in followups:
                followups.append(candidate)
            if len(followups) >= 6:
                break
        if len(followups) >= 6:
            break

    top = candidates[0]
    summary = (
        f"Top match: {result.disease} ({result.confidence * 100:.0f}%) "
        f"from {len(matched)} matched symptom(s)"
    )
    return {
        "matched_symptoms": [m.replace("_", " ") for m in matched],
        "unmatched_symptoms": unmatched,
        "corrections": corrections,
        "top_condition": top,
        "candidates": candidates,
        "followup_symptoms": followups,
        "summary": summary,
        "disclaimer": DISCLAIMER,
    }


def lookup_medicine(
    query: str,
    *,
    limit: int = 10,
    store: MedicineStore | None = None,
) -> dict[str, Any]:
    """Look up medicines by brand/generic name or documented indication."""
    medicines = _get_medicines(store)
    cleaned = str(query).strip()
    clamped_limit = max(1, min(int(limit), 25))

    if not cleaned:
        return {
            "query": "",
            "match_mode": "none",
            "count": 0,
            "medicines": [],
            "summary": "Empty medicine query.",
            "disclaimer": DISCLAIMER,
        }

    entries = medicines.search(cleaned, limit=clamped_limit)
    match_mode = "name"

    if not entries:
        # Secondary search over documented indication columns (case-insensitive substring).
        df = medicines._ensure_loaded()
        use_cols = [c for c in df.columns if c not in {"name", "_name_lower"}]
        lower_q = cleaned.lower()
        indication_mask = None
        for col in use_cols:
            col_mask = df[col].str.lower().str.contains(lower_q, regex=False, na=False)
            indication_mask = col_mask if indication_mask is None else (indication_mask | col_mask)
        if indication_mask is not None:
            matched_df = df.loc[indication_mask].head(clamped_limit)
            if not matched_df.empty:
                match_mode = "indication"
                records = [
                    {
                        "name": str(row["name"]).strip(),
                        "uses": [str(row[c]).strip() for c in use_cols if str(row[c]).strip()],
                    }
                    for _, row in matched_df.iterrows()
                ]
                return {
                    "query": cleaned,
                    "match_mode": match_mode,
                    "count": len(records),
                    "medicines": records,
                    "summary": f"Found {len(records)} medicine(s) matching indication '{cleaned}'",
                    "disclaimer": DISCLAIMER,
                }

    records = [{"name": entry.name, "uses": list(entry.uses)} for entry in entries]
    summary = (
        f"Found {len(records)} medicine(s) matching '{cleaned}'"
        if records
        else f"No local medicine records found for '{cleaned}'"
    )
    return {
        "query": cleaned,
        "match_mode": match_mode if records else "none",
        "count": len(records),
        "medicines": records,
        "summary": summary,
        "disclaimer": DISCLAIMER,
    }


def search_medical_kb(
    query: str,
    *,
    top_k: int = 5,
    retriever: LocalKnowledgeRetriever | None = None,
) -> dict[str, Any]:
    """Search the local TF-IDF medical knowledge base with source provenance."""
    kb = _get_retriever(retriever)
    cleaned = str(query).strip()
    clamped_k = max(1, min(int(top_k), 10))

    if not cleaned:
        return {
            "query": "",
            "count": 0,
            "chunks": [],
            "sources": [],
            "summary": "Empty knowledge base query.",
        }

    chunks = kb.search(cleaned, top_k=clamped_k, max_per_source=2)
    serialized = [
        {
            "source": chunk.source,
            "title": chunk.title,
            "score": round(float(chunk.score), 4),
            "text": chunk.text,
        }
        for chunk in chunks
    ]
    unique_sources = list(dict.fromkeys(chunk.source for chunk in chunks))
    summary = (
        f"Retrieved {len(serialized)} snippet(s) from {', '.join(unique_sources[:4])}"
        if serialized
        else f"No local knowledge snippets matched '{cleaned}'"
    )
    return {
        "query": cleaned,
        "count": len(serialized),
        "chunks": serialized,
        "sources": unique_sources,
        "summary": summary,
    }


def _normalize_conditions(items: Sequence[Any]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for item in items:
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("disease") or "").strip()
            if not name:
                continue
            normalized.append(
                {
                    "name": name,
                    "likelihood": str(item.get("likelihood") or item.get("percent") or "").strip(),
                    "note": str(item.get("note") or item.get("rationale") or "").strip(),
                }
            )
        else:
            text = str(item).strip()
            if text:
                normalized.append({"name": text, "likelihood": "", "note": ""})
    return normalized


def generate_visit_brief(
    chief_complaint: str,
    symptoms: Sequence[str],
    suspected_conditions: Sequence[Any] = (),
    suggested_questions: Sequence[str] = (),
    red_flags: Sequence[str] = (),
    medication_notes: Sequence[str] = (),
    duration: str = "",
) -> dict[str, Any]:
    """Build a structured Pre-Visit Brief for clinical review and HTML export."""
    complaint = str(chief_complaint).strip() or "General health consultation"
    clean_symptoms = [str(s).strip() for s in symptoms if str(s).strip()]
    conditions = _normalize_conditions(suspected_conditions)
    questions = [str(q).strip() for q in suggested_questions if str(q).strip()]
    flags = [str(f).strip() for f in red_flags if str(f).strip()]
    meds = [str(m).strip() for m in medication_notes if str(m).strip()]
    clean_duration = str(duration).strip()

    if not flags:
        flags = [
            "Seek urgent care if symptoms worsen rapidly, fever exceeds 39°C (102.2°F), "
            "or you develop chest pain, severe shortness of breath, stiff neck, or confusion."
        ]

    if not questions:
        questions = [
            "Which diagnostic tests (if any) would you recommend to confirm the cause?",
            "What warning signs mean I should return or seek urgent care sooner?",
        ]

    brief = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "chief_complaint": complaint,
        "duration": clean_duration,
        "symptoms": clean_symptoms,
        "suspected_conditions": conditions,
        "red_flags": flags,
        "suggested_questions": questions,
        "medication_notes": meds,
        "disclaimer": DISCLAIMER,
    }

    md_lines = ["## Pre-Visit Clinical Brief", f"**Chief Complaint:** {complaint}"]
    if clean_duration:
        md_lines.append(f"**Duration / Timeline:** {clean_duration}")
    if clean_symptoms:
        md_lines.append(f"**Reported Symptoms:** {', '.join(clean_symptoms)}")
    if conditions:
        md_lines.extend(["", "### Differential Considerations (Non-Diagnostic)"])
        for cond in conditions:
            suffix = f" — {cond['likelihood']}" if cond["likelihood"] else ""
            note = f": {cond['note']}" if cond["note"] else ""
            md_lines.append(f"- **{cond['name']}**{suffix}{note}")
    if meds:
        md_lines.extend(["", "### Medication & Self-Care Notes"])
        for note in meds:
            md_lines.append(f"- {note}")
    md_lines.extend(["", "### Red-Flag Symptoms (Seek Urgent Care)"])
    for flag in flags:
        md_lines.append(f"- {flag}")
    md_lines.extend(["", "### Questions to Ask Your Clinician"])
    for idx, question in enumerate(questions, start=1):
        md_lines.append(f"{idx}. {question}")
    md_lines.extend(["", "---", f"*{DISCLAIMER}*"])

    return {
        "brief": brief,
        "markdown": "\n".join(md_lines),
        "summary": f"Prepared Pre-Visit Brief for '{complaint}' ({len(clean_symptoms)} symptoms, {len(conditions)} considerations)",
    }


ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]

TOOL_REGISTRY: dict[str, ToolHandler] = {
    "predict_disease": lambda args: predict_disease(
        symptoms=args.get("symptoms") or [],
        top_k=int(args.get("top_k", 5)),
    ),
    "lookup_medicine": lambda args: lookup_medicine(
        query=str(args.get("query", "")),
        limit=int(args.get("limit", 10)),
    ),
    "search_medical_kb": lambda args: search_medical_kb(
        query=str(args.get("query", "")),
        top_k=int(args.get("top_k", 5)),
    ),
    "generate_visit_brief": lambda args: generate_visit_brief(
        chief_complaint=str(args.get("chief_complaint", "")),
        symptoms=args.get("symptoms") or [],
        suspected_conditions=args.get("suspected_conditions") or [],
        suggested_questions=args.get("suggested_questions") or [],
        red_flags=args.get("red_flags") or [],
        medication_notes=args.get("medication_notes") or [],
        duration=str(args.get("duration", "")),
    ),
}


def dispatch_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute a registered medical tool by ``name`` and return its JSON payload."""
    handler = TOOL_REGISTRY.get(name)
    if handler is None:
        raise ValueError(f"Unknown medical tool: {name!r}")
    return handler(arguments)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point invoked by the ChatDoctor ``pi`` extension."""
    parser = argparse.ArgumentParser(
        prog="python -m chatdoctor.tools",
        description="Execute a sandboxed ChatDoctor medical tool and emit JSON.",
    )
    parser.add_argument("tool", choices=sorted(TOOL_REGISTRY.keys()))
    parser.add_argument(
        "--args",
        default="",
        help="Optional JSON object of tool arguments (reads stdin when omitted).",
    )
    parsed = parser.parse_args(list(argv) if argv is not None else None)

    raw_payload = parsed.args.strip()
    if not raw_payload and not sys.stdin.isatty():
        raw_payload = sys.stdin.read().strip()

    try:
        arguments = json.loads(raw_payload) if raw_payload else {}
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        result = dispatch_tool(parsed.tool, arguments)
        output = {"ok": True, "tool": parsed.tool, "data": result}
        sys.stdout.write(json.dumps(output, ensure_ascii=False) + "\n")
        return 0
    except Exception as exc:
        err = {"ok": False, "tool": parsed.tool, "error": str(exc)}
        sys.stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
